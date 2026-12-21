# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""A synchronous database held in memory over an asynchronous one.

``MemoryBank`` is synchronous, because templates, transition conditions and
transforms read it where nothing can be awaited. Given a
:class:`BufferedDatabase`, it reads and writes records in memory, and only
``await bank.refresh()`` and ``await bank.flush()`` reach the database behind it.

Example:
    ```python
    db = AsyncSQLiteDatabase({"path": "notes.db", "table": "notes"})
    await db.connect()

    bank = MemoryBank("notes", schema={}, db=BufferedDatabase(db), storage_mode="external")
    await bank.refresh()         # read the stored records
    bank.add({"name": "Ann"})    # in memory
    await bank.flush()           # stored
    ```
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import weakref
from collections.abc import Awaitable, Callable, Iterable, Mapping
from typing import TYPE_CHECKING

from dataknobs_common.loop_shutdown import LoopShutdownHook, at_loop_shutdown
from dataknobs_data import AsyncDatabase
from dataknobs_data.backends.memory import SyncMemoryDatabase

if TYPE_CHECKING:
    from dataknobs_data import Query, Record
    from dataknobs_data.query_logic import ComplexQuery

logger = logging.getLogger(__name__)

OpenDatabase = Callable[[], Awaitable[AsyncDatabase]]
"""Returns a connected database for the running event loop."""


class BufferedDatabase(SyncMemoryDatabase):
    """Records of an ``AsyncDatabase``, held in memory until flushed.

    Use it from one task at a time, as a conversation's turn does. It does not
    close the database behind it, which belongs to whoever opened that.

    Args:
        behind: The connected database, or an async function returning it,
            called each time it is needed.
    """

    def __init__(self, behind: AsyncDatabase | OpenDatabase) -> None:
        super().__init__()
        self._behind = behind
        self._loaded = False
        # The records as the database behind has them. Every write here stores
        # a new object, so one that is not the same object has changed.
        self._stored: dict[str, Record] = {}
        self._writing = asyncio.Lock()

    @property
    def loaded(self) -> bool:
        """Whether the records have been read, without which none can be used."""
        return self._loaded

    @property
    def has_changes(self) -> bool:
        """Whether something here has yet to be flushed."""
        return bool(self._changed())

    async def load(self, query: Query) -> None:
        """Hold the records matching ``query``, in place of any held now.

        Changes not yet flushed are flushed first.
        """
        await self.flush()
        db = await self._open()
        records = await db.search(query)
        self._storage.clear()
        self._versions.clear()
        self._stored.clear()
        self._loaded = True
        for record in records:
            self._hold(record)

    async def fetch(self, ids: Iterable[str]) -> None:
        """Hold these records too, those of them that are stored."""
        db = await self._open()
        for id in ids:
            if id not in self._storage:
                record = await db.read(id)
                if record is not None:
                    self._hold(record)

    async def flush(self) -> None:
        """Write what has changed here to the database behind.

        A change that cannot be written is undone here, as are those after
        it, so that nothing is read back that is not stored. One whose write
        is cancelled is undone too, though the database may have it by then:
        the next load tells. A record that somebody else has removed is not
        updated, and is removed here.

        Raises:
            Exception: Whatever the database raised for that change.
        """
        async with self._writing:
            changed = self._changed()
            if not changed:
                return
            try:
                db = await self._open()
                for id in list(changed):
                    await self._write(db, id, changed[id])
                    del changed[id]
            except BaseException:
                self._restore(changed)
                raise

    def discard(self) -> None:
        """Undo what has changed here since it was last read or flushed."""
        self._restore(self._changed())

    async def _open(self) -> AsyncDatabase:
        return self._behind if isinstance(self._behind, AsyncDatabase) else await self._behind()

    def _hold(self, record: Record) -> None:
        id = self.create(record)
        self._stored[id] = self._storage[id]

    def _changed(self) -> dict[str, Record | None]:
        """The records to write by ID, ``None`` for one to delete. Deletions come first."""
        changed: dict[str, Record | None] = {
            id: None for id in self._stored if id not in self._storage
        }
        changed.update(
            (id, record)
            for id, record in self._storage.items()
            if self._stored.get(id) is not record
        )
        return changed

    async def _write(self, db: AsyncDatabase, id: str, record: Record | None) -> None:
        if record is None:
            await db.delete(id)
            del self._stored[id]
        elif id not in self._stored:
            await db.create(record.copy(deep=True))
            self._stored[id] = record
        elif await db.update(id, record.copy(deep=True)):
            self._stored[id] = record
        else:
            logger.warning("Record %s was removed by another writer; it is not updated", id)
            del self._stored[id]
            self._restore({id: record})

    def _restore(self, changed: Mapping[str, Record | None]) -> None:
        """Put these records back as they are stored."""
        for id, record in changed.items():
            if self._storage.get(id) is not record:
                continue  # Changed again since, and still to be flushed
            if id in self._stored:
                self._storage[id] = self._stored[id]
                self._versions[id] = self._next_version()
            else:
                self._storage.pop(id, None)
                self._versions.pop(id, None)

    # -- Nothing is read or written before it is loaded --

    def _check_loaded(self) -> None:
        if not self._loaded:
            raise RuntimeError(
                "These records have not been read from their database yet. "
                "Call `await bank.refresh()` first; a wizard does as a turn opens."
            )

    def create(self, record: Record) -> str:
        self._check_loaded()
        return super().create(record)

    def read(self, id: str) -> Record | None:
        self._check_loaded()
        return super().read(id)

    def search(self, query: Query | ComplexQuery) -> list[Record]:
        self._check_loaded()
        return super().search(query)

    def count(self, query: Query | None = None) -> int:
        self._check_loaded()
        return super().count(query)


class _LoopDatabases:
    """The databases open on one event loop."""

    def __init__(self) -> None:
        self.opening = asyncio.Lock()
        self.seeding = asyncio.Lock()
        self.open: dict[str, AsyncDatabase] = {}
        self.shutdown: LoopShutdownHook | None = None


class BankConnections:
    """The databases behind a wizard's banks, each opened once and shared.

    A connection belongs to the event loop it was opened on, so each loop has
    its own, and they are closed on that loop: by :meth:`close`, or as the
    loop shuts down (see :func:`~dataknobs_common.loop_shutdown.at_loop_shutdown`).
    Those of a loop closed without shutting down cannot be closed, and are
    dropped.

    Args:
        holder: What holds these databases, as log messages name it.
    """

    def __init__(self, holder: str = "memory bank") -> None:
        self._holder = holder
        self._by_loop: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _LoopDatabases] = (
            weakref.WeakKeyDictionary()
        )

    async def get(self, name: str, create: Callable[[], AsyncDatabase]) -> AsyncDatabase:
        """Bank ``name``'s database on the running loop, connected.

        Args:
            name: The bank's name.
            create: Makes the database, if it is not open yet.
        """
        databases = self._of_running_loop()
        async with databases.opening:
            if name not in databases.open:
                if databases.shutdown is None:
                    loop = asyncio.get_running_loop()
                    databases.shutdown = await at_loop_shutdown(lambda: self._close_loop(loop))
                # Off the loop: reading a backend's settings may read a file
                db = await asyncio.to_thread(create)
                try:
                    await db.connect()
                except BaseException:
                    with contextlib.suppress(Exception):
                        await db.close()
                    raise
                databases.open[name] = db
            return databases.open[name]

    def seeding(self) -> asyncio.Lock:
        """Held to add a bank's first records, so that two tasks do not both."""
        return self._of_running_loop().seeding

    def _of_running_loop(self) -> _LoopDatabases:
        for loop in [loop for loop in self._by_loop if loop.is_closed()]:
            dropped = self._by_loop.pop(loop)
            if dropped.shutdown is not None:
                dropped.shutdown.cancel()
            if dropped.open:
                logger.warning(
                    "The databases of %ss %s were not closed: their event "
                    "loop was closed without shutting down its asynchronous generators",
                    self._holder,
                    sorted(dropped.open),
                )
        return self._by_loop.setdefault(asyncio.get_running_loop(), _LoopDatabases())

    async def close(self) -> None:
        """Close the running loop's databases.

        Those of another loop that is still open are closed as that loop
        shuts down, since only that loop can close them.
        """
        loop = asyncio.get_running_loop()
        databases = self._by_loop.get(loop)
        if databases is not None and databases.shutdown is not None:
            databases.shutdown.cancel()
        await self._close_loop(loop)

    async def _close_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Close the databases of ``loop``, which is the running loop."""
        databases = self._by_loop.pop(loop, None)
        for name, db in (databases.open if databases else {}).items():
            try:
                await db.close()
            except Exception:
                logger.exception("Error closing the database of %s '%s'", self._holder, name)
