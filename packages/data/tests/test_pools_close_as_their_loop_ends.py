"""A pool the manager holds for an event loop is closed as that loop shuts down.

A pool belongs to the loop it was opened on and cannot be closed from any
other, so one still held when its loop ends is closed then, on that loop.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dataknobs_data.backends.sqlite_async import AsyncSQLiteDatabase
from dataknobs_data.pooling import BasePoolConfig, ConnectionPoolManager


@dataclass
class _FileConfig(BasePoolConfig):
    path: str

    def to_connection_string(self) -> str:
        return self.path

    def to_hash_key(self) -> tuple:
        return (self.path,)


async def _open(config: BasePoolConfig) -> AsyncSQLiteDatabase:
    db = AsyncSQLiteDatabase({"path": config.to_connection_string(), "table": "t"})
    await db.connect()
    return db


async def _close(db: AsyncSQLiteDatabase) -> None:
    await db.close()


def test_a_pool_still_held_is_closed_as_its_loop_ends(tmp_path: Path) -> None:
    manager: ConnectionPoolManager[Any] = ConnectionPoolManager()
    config = _FileConfig(str(tmp_path / "pool.db"))
    pools: list[AsyncSQLiteDatabase] = []

    async def hold() -> None:
        pools.append(await manager.get_pool(config, _open, close_pool_func=_close))

    asyncio.run(hold())
    asyncio.run(hold())

    assert len(pools) == 2
    assert pools[0] is not pools[1]
    assert [pool.db for pool in pools] == [None, None], "a pool outlived its event loop"
    assert manager.get_pool_count() == 0


def test_a_pool_released_before_its_loop_ends_is_closed_once(tmp_path: Path) -> None:
    manager: ConnectionPoolManager[Any] = ConnectionPoolManager()
    config = _FileConfig(str(tmp_path / "pool.db"))
    closes: list[AsyncSQLiteDatabase] = []

    async def close(db: AsyncSQLiteDatabase) -> None:
        closes.append(db)
        await db.close()

    async def hold_and_release() -> None:
        await manager.get_pool(config, _open, close_pool_func=close)
        await manager.release_pool(config)
        assert len(closes) == 1

    asyncio.run(hold_and_release())

    assert len(closes) == 1
    assert manager.get_pool_count() == 0
