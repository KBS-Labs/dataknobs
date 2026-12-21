"""Two callers opening a SQLite embedding cache at once open one connection.

``SqliteEmbeddingCache.initialize`` checked for an open connection and then
awaited before setting one, so two calls at once both connected, and the first
connection, with its worker thread, was never closed.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

from dataknobs_llm.llm.providers.caching import SqliteEmbeddingCache


def _connections() -> int:
    """Aiosqlite's worker threads, one per open connection, named for their target."""
    return sum("_connection_worker_thread" in t.name for t in threading.enumerate())


async def test_opening_a_cache_at_once_opens_one_connection(tmp_path: Path) -> None:
    before = _connections()
    cache = SqliteEmbeddingCache(tmp_path / "cache.db")
    await asyncio.gather(cache.initialize(), cache.initialize())
    try:
        assert _connections() - before == 1
    finally:
        await cache.close()
    assert _connections() == before
