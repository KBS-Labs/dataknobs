"""A process that never closes an async SQLite database still exits."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPT = """
import asyncio, sys
from dataknobs_data import Record
from dataknobs_data.backends.sqlite_async import AsyncSQLiteDatabase

db = AsyncSQLiteDatabase({"path": sys.argv[1], "table": "notes"})

async def main():
    await db.connect()
    await db.create(Record({"name": "Ann"}))

asyncio.run(main())
"""


def test_a_database_never_closed_does_not_keep_the_process(tmp_path: Path) -> None:
    subprocess.run(
        [sys.executable, "-c", SCRIPT, str(tmp_path / "notes.db")], check=True, timeout=30
    )
