# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""I/O adapters for specific data sources.

This module provides adapters for different I/O sources like files, databases, and APIs.
"""

import asyncio
import csv
import json
from pathlib import Path
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, Dict, List, Union, AsyncIterator, Iterator
import aiofiles
from dataknobs_common.async_iter import aclosing_iter
from dataknobs_data import AsyncDatabase, Record, Query

from .base import IOConfig, IOMode, IOFormat, IOProvider, AsyncIOProvider, SyncIOProvider, IOAdapter

if TYPE_CHECKING:
    import aiohttp
    import requests


class FileIOAdapter(IOAdapter):
    """Adapter for file-based I/O operations."""

    def adapt_config(self, config: IOConfig) -> Dict[str, Any]:
        """Adapt configuration for file operations."""
        return {
            "path": config.source,
            "mode": self._get_file_mode(config.mode),
            "encoding": config.encoding,
            "buffering": config.buffer_size,
        }

    def adapt_data(self, data: Any, direction: IOMode) -> Any:
        """Adapt data format for file operations."""
        if self.format == IOFormat.JSON:
            if direction == IOMode.WRITE:
                return json.dumps(data)
            else:
                return json.loads(data) if isinstance(data, str) else data
        elif self.format == IOFormat.CSV:
            if direction == IOMode.WRITE:
                return self._dict_to_csv_row(data)
            else:
                return self._csv_row_to_dict(data)
        return data

    def create_provider(self, config: IOConfig, is_async: bool = True) -> IOProvider:
        """Create file I/O provider."""
        if is_async:
            return AsyncFileProvider(config)
        return SyncFileProvider(config)

    def _get_file_mode(self, mode: IOMode) -> str:
        """Convert IOMode to file mode string."""
        mode_map = {
            IOMode.READ: "r",
            IOMode.WRITE: "w",
            IOMode.APPEND: "a",
            IOMode.STREAM: "r",
            IOMode.BATCH: "r",
        }
        return mode_map.get(mode, "r")

    def _dict_to_csv_row(self, data: Dict[str, Any]) -> List[Any]:
        """Convert dictionary to CSV row."""
        return list(data.values())

    def _csv_row_to_dict(self, row: List[Any], headers: List[str] | None = None) -> Dict[str, Any]:
        """Convert CSV row to dictionary."""
        if headers:
            return dict(zip(headers, row, strict=False))
        return {f"col_{i}": val for i, val in enumerate(row)}


class AsyncFileProvider(AsyncIOProvider):
    """Async file I/O provider."""

    def __init__(self, config: IOConfig):
        super().__init__(config)
        self.file_handle = None
        self.adapter = FileIOAdapter()

    async def open(self) -> None:
        """Open file for async I/O."""
        mode = self.adapter._get_file_mode(self.config.mode)
        self.file_handle = await aiofiles.open(
            self.config.source, mode=mode, encoding=self.config.encoding
        )
        self._is_open = True

    async def close(self) -> None:
        """Close file handle."""
        if self.file_handle:
            await self.file_handle.close()  # type: ignore[unreachable]
        self._is_open = False

    async def validate(self) -> bool:
        """Validate file path and permissions."""
        path = Path(self.config.source)  # type: ignore
        if self.config.mode == IOMode.READ:
            return path.exists() and path.is_file()
        return path.parent.exists()

    async def read(self, **kwargs) -> Any:
        """Read entire file."""
        if not self.file_handle:
            await self.open()
        content = await self.file_handle.read()
        return self._parse_content(content)

    async def write(self, data: Any, **kwargs) -> None:
        """Write data to file."""
        if not self.file_handle:
            await self.open()
        content = self._format_content(data)
        await self.file_handle.write(content)

    async def stream_read(self, **kwargs) -> AsyncIterator[Any]:
        """Stream read file line by line."""
        if not self.file_handle:
            await self.open()
        async for line in self.file_handle:
            yield self._parse_line(line)

    async def stream_write(self, data_stream: AsyncIterator[Any], **kwargs) -> None:
        """Stream write data to file."""
        if not self.file_handle:
            await self.open()
        async for data in data_stream:
            content = self._format_content(data)
            await self.file_handle.write(content + "\n")

    async def batch_read(self, batch_size: int | None = None, **kwargs) -> AsyncIterator[List[Any]]:
        """Read file in batches.

        Drives ``stream_read`` under
        :func:`~dataknobs_common.async_iter.aclosing_iter`, so closing this
        generator closes that one. ``stream_read`` is an override point, and
        the database sibling's holds a database read --- a rule the twins
        state differently is one a reader cannot rely on.
        """
        batch_size = batch_size or self.config.batch_size
        batch = []
        async with aclosing_iter(self.stream_read(**kwargs)) as items:
            async for item in items:
                batch.append(item)
                if len(batch) >= batch_size:
                    yield batch
                    batch = []
        if batch:
            yield batch

    async def batch_write(self, batches: AsyncIterator[List[Any]], **kwargs) -> None:
        """Write data in batches."""
        async for batch in batches:
            for item in batch:
                await self.write(item, **kwargs)

    def _parse_content(self, content: str) -> Any:
        """Parse file content based on format."""
        if self.config.format == IOFormat.JSON:
            return json.loads(content)
        elif self.config.format == IOFormat.CSV:
            return list(csv.DictReader(content.splitlines()))
        return content

    def _parse_line(self, line: str) -> Any:
        """Parse single line based on format."""
        line = line.strip()
        if self.config.format == IOFormat.JSON:
            return json.loads(line)
        return line

    def _format_content(self, data: Any) -> str:
        """Format data for writing based on format."""
        if self.config.format == IOFormat.JSON:
            return json.dumps(data, indent=2)
        return str(data)


class SyncFileProvider(SyncIOProvider):
    """Synchronous file I/O provider."""

    def __init__(self, config: IOConfig):
        super().__init__(config)
        self.file_handle = None
        self.adapter = FileIOAdapter()

    def open(self) -> None:
        """Open file for sync I/O."""
        mode = self.adapter._get_file_mode(self.config.mode)
        self.file_handle = open(
            self.config.source,  # type: ignore
            mode=mode,
            encoding=self.config.encoding,
            buffering=self.config.buffer_size,
        )
        self._is_open = True

    def close(self) -> None:
        """Close file handle."""
        if self.file_handle:
            self.file_handle.close()  # type: ignore[unreachable]
        self._is_open = False

    def validate(self) -> bool:
        """Validate file path and permissions."""
        path = Path(self.config.source)  # type: ignore
        if self.config.mode == IOMode.READ:
            return path.exists() and path.is_file()
        return path.parent.exists()

    def read(self, **kwargs) -> Any:
        """Read entire file."""
        if not self.file_handle:
            self.open()
        return self.file_handle.read()

    def write(self, data: Any, **kwargs) -> None:
        """Write data to file."""
        if not self.file_handle:
            self.open()
        self.file_handle.write(str(data))

    def stream_read(self, **kwargs) -> Iterator[Any]:
        """Stream read file line by line."""
        if not self.file_handle:
            self.open()
        for line in self.file_handle:
            yield line.strip()

    def stream_write(self, data_stream: Iterator[Any], **kwargs) -> None:
        """Stream write data to file."""
        if not self.file_handle:
            self.open()
        for data in data_stream:
            self.file_handle.write(str(data) + "\n")

    def batch_read(self, batch_size: int | None = None, **kwargs) -> Iterator[List[Any]]:
        """Read file in batches."""
        batch_size = batch_size or self.config.batch_size
        batch = []
        for item in self.stream_read(**kwargs):
            batch.append(item)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def batch_write(self, batches: Iterator[List[Any]], **kwargs) -> None:
        """Write data in batches."""
        for batch in batches:
            for item in batch:
                self.write(item, **kwargs)


class DatabaseIOAdapter(IOAdapter):
    """Adapter for database I/O operations."""

    def adapt_config(self, config: IOConfig) -> Dict[str, Any]:
        """Adapt configuration for database operations."""
        if isinstance(config.source, dict):
            return config.source
        # Parse connection string if needed
        return {"connection_string": config.source}

    def adapt_data(self, data: Any, direction: IOMode) -> Any:
        """Adapt data format for database operations."""
        if isinstance(data, Record):
            return data.to_dict() if direction == IOMode.WRITE else data
        return data

    def create_provider(self, config: IOConfig, is_async: bool = True) -> IOProvider:
        """Create database I/O provider."""
        if is_async:
            return AsyncDatabaseProvider(config)
        return SyncDatabaseProvider(config)


class AsyncDatabaseProvider(AsyncIOProvider):
    """Async database I/O provider."""

    def __init__(self, config: IOConfig):
        super().__init__(config)
        self.db = None
        self.adapter = DatabaseIOAdapter()

    async def open(self) -> None:
        """Open database connection."""
        db_config = self.adapter.adapt_config(self.config)
        self.db = await AsyncDatabase.create(
            db_config.get("type", "postgresql"),
            db_config,  # type: ignore
        )
        self._is_open = True

    async def close(self) -> None:
        """Close database connection."""
        if self.db:
            await self.db.close()  # type: ignore[unreachable]
        self._is_open = False

    async def validate(self) -> bool:
        """Validate database connection."""
        try:
            if self.db:
                # Test connection with simple query
                await self.db.execute("SELECT 1")  # type: ignore[unreachable]
                return True
        except Exception:
            return False
        return False

    async def read(self, query: Union[str, Query] = None, **kwargs) -> List[Dict[str, Any]]:
        """Read data from database."""
        if not self.db:
            await self.open()
        if isinstance(query, str):
            query = Query(query)  # type: ignore
        results = await self.db.read(query)
        return [r.to_dict() for r in results]

    async def write(self, data: Any, table: str = None, **kwargs) -> None:
        """Write data to database."""
        if not self.db:
            await self.open()
        if isinstance(data, dict):
            data = [data]
        for item in data:
            await self.db.upsert(table, item)

    async def stream_read(
        self, query: Union[str, Query] = None, **kwargs
    ) -> AsyncIterator[Dict[str, Any]]:
        """Stream read from database.

        The database read is driven under
        :func:`~dataknobs_common.async_iter.aclosing_iter`, so closing this
        generator closes it. A consumer that takes a prefix and breaks leaves
        this one suspended, and a bare ``async for`` does not close what it
        was iterating --- which on a Postgres source is a pooled connection
        inside an open transaction.
        """
        if not self.db:
            await self.open()
        if isinstance(query, str):
            query = Query(query)  # type: ignore
        async with aclosing_iter(self.db.stream_read(query)) as records:
            async for record in records:
                yield record.to_dict()

    async def stream_write(
        self, data_stream: AsyncIterator[Any], table: str = None, **kwargs
    ) -> None:
        """Stream write to database."""
        if not self.db:
            await self.open()
        async for data in data_stream:
            await self.db.upsert(table, data)

    async def batch_read(
        self, query: Union[str, Query] = None, batch_size: int | None = None, **kwargs
    ) -> AsyncIterator[List[Dict[str, Any]]]:
        """Read from database in batches.

        Two delegating frames over one read --- this one and ``stream_read``
        --- so both close what they drive, or the chain breaks at whichever
        one does not.
        """
        batch_size = batch_size or self.config.batch_size
        batch = []
        async with aclosing_iter(self.stream_read(query, **kwargs)) as items:
            async for item in items:
                batch.append(item)
                if len(batch) >= batch_size:
                    yield batch
                    batch = []
        if batch:
            yield batch

    async def batch_write(
        self, batches: AsyncIterator[List[Any]], table: str = None, **kwargs
    ) -> None:
        """Write to database in batches."""
        if not self.db:
            await self.open()
        async for batch in batches:
            # Use bulk insert if available
            await self.db.bulk_upsert(table, batch)


class SyncDatabaseProvider(SyncIOProvider):
    """Synchronous database I/O provider."""

    def __init__(self, config: IOConfig):
        super().__init__(config)
        self.db = None
        self.adapter = DatabaseIOAdapter()

    def open(self) -> None:
        """Open database connection."""
        import sqlite3

        # For sync operations, use sqlite3 as a simple fallback
        db_config = self.adapter.adapt_config(self.config)
        db_path = db_config.get("path", ":memory:")
        self.db = sqlite3.connect(db_path)
        self.db.row_factory = sqlite3.Row  # Enable dict-like access
        self._is_open = True

    def close(self) -> None:
        """Close database connection."""
        if self.db:
            self.db.close()  # type: ignore[unreachable]
        self._is_open = False

    def validate(self) -> bool:
        """Validate database connection."""
        try:
            if self.db:
                # Test connection with simple query
                self.db.execute("SELECT 1").fetchone()  # type: ignore[unreachable]
                return True
        except Exception:
            return False
        return False

    def read(self, query: str = None, **kwargs) -> List[Dict[str, Any]]:
        """Read data from database."""
        if not self.db:
            self.open()
        if not query:
            query = "SELECT * FROM data"
        cursor = self.db.execute(query)
        return [dict(row) for row in cursor.fetchall()]

    def write(self, data: Any, table: str = "data", **kwargs) -> None:
        """Write data to database."""
        if not self.db:
            self.open()
        if isinstance(data, dict):
            data = [data]
        for item in data:
            # Simple upsert using INSERT OR REPLACE
            columns = ", ".join(item.keys())
            placeholders = ", ".join(["?" for _ in item.keys()])
            query = f"INSERT OR REPLACE INTO {table} ({columns}) VALUES ({placeholders})"
            self.db.execute(query, list(item.values()))
        self.db.commit()

    def stream_read(self, query: str = None, **kwargs) -> Iterator[Dict[str, Any]]:
        """Stream read from database."""
        if not self.db:
            self.open()
        if not query:
            query = "SELECT * FROM data"
        cursor = self.db.execute(query)
        for row in cursor:
            yield dict(row)

    def stream_write(self, data_stream: Iterator[Any], table: str = "data", **kwargs) -> None:
        """Stream write to database."""
        if not self.db:
            self.open()
        for data in data_stream:
            self.write(data, table, **kwargs)

    def batch_read(
        self, query: str = None, batch_size: int | None = None, **kwargs
    ) -> Iterator[List[Dict[str, Any]]]:
        """Read from database in batches."""
        batch_size = batch_size or self.config.batch_size
        batch = []
        for item in self.stream_read(query, **kwargs):
            batch.append(item)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def batch_write(self, batches: Iterator[List[Any]], table: str = "data", **kwargs) -> None:
        """Write to database in batches."""
        if not self.db:
            self.open()
        for batch in batches:
            self.write(batch, table, **kwargs)


class HTTPIOAdapter(IOAdapter):
    """Adapter for HTTP/API I/O operations."""

    def adapt_config(self, config: IOConfig) -> Dict[str, Any]:
        """Adapt configuration for HTTP operations."""
        return {
            "url": config.source,
            "headers": config.headers or {},
            "timeout": config.timeout,
            "retry_count": config.retry_count,
        }

    def adapt_data(self, data: Any, direction: IOMode) -> Any:
        """Adapt data format for HTTP operations."""
        if direction == IOMode.WRITE and not isinstance(data, (str, bytes)):
            return json.dumps(data)
        elif direction == IOMode.READ and isinstance(data, bytes):
            return json.loads(data.decode("utf-8"))
        return data

    @staticmethod
    def request_body(
        data: Any,
        headers: Mapping[str, str] | None = None,
        configured: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """The ``data=`` and ``headers=`` that send ``data`` as a request body.

        Text and bytes go as given. Anything else is serialised here, with
        ``json.dumps``, and labelled ``application/json`` unless the request's
        ``headers`` or the provider's ``configured`` headers already name a
        content type. Posting the JSON text with no label at all is what this
        replaced: ``requests`` then sent no content type and ``aiohttp``
        ``text/plain``.

        Serialised here rather than handed to each library's ``json=``,
        because the two disagree: ``requests`` refuses ``NaN``, ``aiohttp``
        sends it, and both read ``json=None`` as "no body" rather than
        ``null``. One serialiser keeps both providers sending the same bytes.

        Args:
            data: What to send.
            headers: The request's own headers; copied, never written.
            configured: The provider's configured headers, which its session
                sends with every request.

        Raises:
            TypeError: If ``data`` is not text, bytes or JSON-serialisable.
        """
        sent = dict(headers or {})
        if isinstance(data, (str, bytes)):
            return {"data": data, "headers": sent}
        if not _names_header("content-type", sent, configured):
            sent["Content-Type"] = "application/json"
        return {"data": json.dumps(data), "headers": sent}

    @staticmethod
    def page_params(params: Mapping[str, Any] | None, page: int, limit: int) -> dict[str, Any]:
        """The query parameters for one page of a paginated read.

        A new dict each time: the caller's ``params`` is read, never written,
        so a dict reused across reads does not carry one read's page into the
        next.
        """
        return {**(params or {}), "page": page, "limit": limit}

    @staticmethod
    def stream_records(lines: Iterable[bytes | str]) -> Iterator[Any]:
        """Read a line-delimited stream (NDJSON, server-sent lines).

        A line that holds only whitespace is skipped, as a keep-alive is. A
        line of JSON is yielded decoded, and any other line as its text. The
        line ending is removed, whether the transport kept it (``aiohttp``)
        or not (``requests``), so the two providers read one stream alike.
        """
        for line in lines:
            text = line.decode("utf-8") if isinstance(line, bytes) else line
            text = text.rstrip("\r\n")
            if not text.strip():
                continue
            try:
                yield json.loads(text)
            except json.JSONDecodeError:
                yield text

    def create_provider(self, config: IOConfig, is_async: bool = True) -> IOProvider:
        """Create HTTP I/O provider."""
        if is_async:
            return AsyncHTTPProvider(config)
        return SyncHTTPProvider(config)


def _names_header(name: str, *headers: Mapping[str, str] | None) -> bool:
    """Whether any of ``headers`` names ``name``, ignoring case."""
    return any(key.lower() == name for mapping in headers if mapping for key in mapping)


def _http_url(config: IOConfig) -> str:
    """The URL an HTTP provider talks to, refused unless it is one.

    ``IOConfig.source`` also carries a database's connection dict, which an
    HTTP provider can do nothing with; it is refused at construction rather
    than at the first request.
    """
    if not isinstance(config.source, str):
        raise ValueError(f"an HTTP provider needs a URL as its source, not {config.source!r}")
    return config.source


# Seconds to sleep after aiohttp ClientSession.close() so that SSL transport
# callbacks can drain before event loop shutdown.  See dk-29 for full context.
_AIOHTTP_DRAIN_SECS = 0.25


class AsyncHTTPProvider(AsyncIOProvider):
    """Async HTTP/API I/O provider."""

    def __init__(self, config: IOConfig):
        super().__init__(config)
        _http_url(config)
        self.session: aiohttp.ClientSession | None = None
        self.adapter = HTTPIOAdapter()

    @property
    def url(self) -> str:
        """The endpoint, read from the configuration each time it is used."""
        return _http_url(self.config)

    async def open(self) -> None:
        """Open HTTP session. Opening an open provider keeps its session."""
        await self._open_session()

    async def _open_session(self) -> "aiohttp.ClientSession":
        """The session, opened first if it is not open."""
        import aiohttp

        if self.session is None:
            self.session = aiohttp.ClientSession(
                headers=self.config.headers,
                timeout=aiohttp.ClientTimeout(total=self.config.timeout),
            )
        self._is_open = True
        return self.session

    async def close(self) -> None:
        """Close HTTP session."""
        if self.session:
            await self.session.close()
            await asyncio.sleep(_AIOHTTP_DRAIN_SECS)
        # A closed session cannot be reused, so drop it: the next request
        # opens a new one, as the synchronous provider's does.
        self.session = None
        self._is_open = False

    async def validate(self) -> bool:
        """Validate HTTP endpoint."""
        try:
            if self.session:
                async with self.session.head(self.url) as response:
                    return response.status < 400
        except Exception:
            return False
        return False

    async def read(self, **kwargs: Any) -> Any:
        """Read data from HTTP endpoint."""
        session = await self._open_session()
        async with session.get(self.url, **kwargs) as response:
            response.raise_for_status()
            if "json" in response.content_type:
                return await response.json()
            return await response.text()

    async def write(self, data: Any, **kwargs: Any) -> None:
        """Write data to HTTP endpoint."""
        session = await self._open_session()
        body = self.adapter.request_body(data, kwargs.pop("headers", None), self.config.headers)
        async with session.post(self.url, **body, **kwargs) as response:
            response.raise_for_status()

    async def stream_read(self, **kwargs: Any) -> AsyncIterator[Any]:
        """Stream read from HTTP endpoint (e.g., SSE)."""
        session = await self._open_session()
        async with session.get(self.url, **kwargs) as response:
            response.raise_for_status()
            async for line in response.content:
                for record in self.adapter.stream_records((line,)):
                    yield record

    async def stream_write(self, data_stream: AsyncIterator[Any], **kwargs: Any) -> None:
        """Stream write to HTTP endpoint using chunked transfer encoding.

        This method supports both chunked upload for large files and
        streaming of multiple records to an API endpoint.

        Args:
            data_stream: Async iterator of data chunks or records
            **kwargs: Additional arguments including:
                - upload_mode: 'chunked' sends the stream as one request body
                  of bytes (``str`` chunks are UTF-8 encoded); 'stream'
                  (the default) writes each item as its own request
                - content_type: For 'chunked', the body's content type
                  (default: application/octet-stream)
                - url: For 'chunked', where to send it (default: the source)
                - headers: For 'chunked', added to the configured headers
        """
        upload_mode = kwargs.pop("upload_mode", "stream")

        if upload_mode == "chunked":
            await self._chunked_file_upload(data_stream, **kwargs)
        else:
            await self._stream_records(data_stream, **kwargs)

    async def _chunked_file_upload(self, data_stream: AsyncIterator[Any], **kwargs: Any) -> None:
        """Upload a file using chunked transfer encoding.

        Args:
            data_stream: Async iterator yielding file chunks (bytes)
            **kwargs: Additional arguments
        """
        session = await self._open_session()

        url = kwargs.get("url", self.url)
        # A copy: the caller's dict is not the provider's to write into. The
        # configured headers come from the session, as for every request.
        # aiohttp chunks a body it is given as an async iterator itself, and
        # refuses one whose headers also set Transfer-Encoding, so a caller's
        # is dropped. The content type is `content_type` if given, else the
        # caller's or the configured one, else application/octet-stream.
        headers = {
            k: v
            for k, v in (kwargs.get("headers") or {}).items()
            if k.lower() != "transfer-encoding"
        }
        if "content_type" in kwargs:
            headers = {k: v for k, v in headers.items() if k.lower() != "content-type"}
            headers["Content-Type"] = kwargs["content_type"]
        elif not _names_header("content-type", headers, self.config.headers):
            headers["Content-Type"] = "application/octet-stream"

        async def chunk_generator() -> AsyncIterator[bytes]:
            """Generate chunks for upload."""
            async for chunk in data_stream:
                if isinstance(chunk, str):
                    encoded_chunk = chunk.encode("utf-8")
                    yield encoded_chunk
                else:
                    yield chunk

        async with session.post(url, data=chunk_generator(), headers=headers) as response:
            response.raise_for_status()
            # Read, then discarded. `stream_write` is `-> None` on the
            # abstract base and in all seven adapters, so a response body
            # has nowhere to go. Kept as a read because draining the body is
            # what releases the connection.
            _ = (
                await response.json()
                if response.content_type == "application/json"
                else await response.text()
            )

    async def _stream_records(self, data_stream: AsyncIterator[Any], **kwargs: Any) -> None:
        """Stream individual records to an API endpoint.

        Args:
            data_stream: Async iterator yielding records
            **kwargs: Additional arguments
        """
        # Existing implementation for streaming individual records
        async for data in data_stream:
            await self.write(data, **kwargs)

    async def chunked_upload_from_file(
        self, file_path: str, chunk_size: int = 8192, **kwargs: Any
    ) -> None:
        """Upload a file as one request whose body is sent in chunks.

        Args:
            file_path: Path to the file to upload
            chunk_size: Bytes read from the file per chunk
            **kwargs: As :meth:`stream_write` takes for ``upload_mode='chunked'``

        Raises:
            aiohttp.ClientResponseError: If the server answers with an error.
        """
        import aiofiles

        async def read_chunks() -> AsyncIterator[bytes]:
            """Read file in chunks."""
            async with aiofiles.open(file_path, "rb") as f:
                while True:
                    chunk = await f.read(chunk_size)
                    if not chunk:
                        break
                    yield chunk

        kwargs["upload_mode"] = "chunked"
        await self.stream_write(read_chunks(), **kwargs)

    async def batch_read(
        self, batch_size: int | None = None, **kwargs: Any
    ) -> AsyncIterator[List[Any]]:
        """Read from HTTP endpoint in batches (pagination)."""
        batch_size = batch_size or self.config.batch_size
        page = 0
        while True:
            params = self.adapter.page_params(kwargs.get("params"), page, batch_size)
            data = await self.read(**{**kwargs, "params": params})
            if not data:
                break

            yield data if isinstance(data, list) else [data]
            page += 1

    async def batch_write(self, batches: AsyncIterator[List[Any]], **kwargs: Any) -> None:
        """Write to HTTP endpoint in batches."""
        async for batch in batches:
            # Send batch as single request
            await self.write(batch, **kwargs)


class SyncHTTPProvider(SyncIOProvider):
    """Synchronous HTTP/API I/O provider."""

    def __init__(self, config: IOConfig):
        super().__init__(config)
        _http_url(config)
        self.session: requests.Session | None = None
        self.adapter = HTTPIOAdapter()

    @property
    def url(self) -> str:
        """The endpoint, read from the configuration each time it is used."""
        return _http_url(self.config)

    def open(self) -> None:
        """Open HTTP session. Opening an open provider keeps its session."""
        self._open_session()

    def _open_session(self) -> "requests.Session":
        """The session, opened first if it is not open."""
        import requests

        if self.session is None:
            self.session = requests.Session()
            if self.config.headers:
                self.session.headers.update(self.config.headers)
        self._is_open = True
        return self.session

    def close(self) -> None:
        """Close HTTP session."""
        if self.session:
            self.session.close()
        self.session = None
        self._is_open = False

    def validate(self) -> bool:
        """Validate HTTP endpoint."""
        try:
            if self.session:
                response = self.session.head(self.url, timeout=self.config.timeout or 30)
                return response.status_code < 400
        except Exception:
            return False
        return False

    def read(self, **kwargs: Any) -> Any:
        """Read data from HTTP endpoint."""
        session = self._open_session()
        response = session.get(self.url, timeout=self.config.timeout or 30, **kwargs)
        response.raise_for_status()

        if "json" in response.headers.get("content-type", "").lower():
            return response.json()
        return response.text

    def write(self, data: Any, **kwargs: Any) -> None:
        """Write data to HTTP endpoint."""
        session = self._open_session()
        body = self.adapter.request_body(data, kwargs.pop("headers", None), self.config.headers)
        response = session.post(self.url, **body, timeout=self.config.timeout or 30, **kwargs)
        response.raise_for_status()

    def stream_read(self, **kwargs: Any) -> Iterator[Any]:
        """Stream read from HTTP endpoint."""
        session = self._open_session()
        response = session.get(self.url, stream=True, timeout=self.config.timeout or 30, **kwargs)
        response.raise_for_status()

        yield from self.adapter.stream_records(response.iter_lines())

    def stream_write(self, data_stream: Iterator[Any], **kwargs: Any) -> None:
        """Stream write to HTTP endpoint."""
        # For sync HTTP, write each item individually
        for data in data_stream:
            self.write(data, **kwargs)

    def batch_read(self, batch_size: int | None = None, **kwargs: Any) -> Iterator[List[Any]]:
        """Read from HTTP endpoint in batches (pagination)."""
        batch_size = batch_size or self.config.batch_size
        page = 0
        while True:
            params = self.adapter.page_params(kwargs.get("params"), page, batch_size)
            data = self.read(**{**kwargs, "params": params})
            if not data:
                break

            yield data if isinstance(data, list) else [data]
            page += 1

    def batch_write(self, batches: Iterator[List[Any]], **kwargs: Any) -> None:
        """Write to HTTP endpoint in batches."""
        for batch in batches:
            # Send batch as single request
            self.write(batch, **kwargs)


class StreamIOAdapter(IOAdapter):
    """Adapter for stream-based I/O operations."""

    def adapt_config(self, config: IOConfig) -> Dict[str, Any]:
        """Adapt configuration for stream operations."""
        return {
            "buffer_size": config.buffer_size,
            "chunk_size": config.batch_size,
        }

    def adapt_data(self, data: Any, direction: IOMode) -> Any:
        """Adapt data format for stream operations."""
        return data

    def create_provider(self, config: IOConfig, is_async: bool = True) -> IOProvider:
        """Create stream I/O provider."""
        # Determine the underlying source type and create appropriate provider
        if isinstance(config.source, str):
            if config.source.startswith(("http://", "https://")):
                return HTTPIOAdapter().create_provider(config, is_async)
            else:
                return FileIOAdapter().create_provider(config, is_async)
        elif isinstance(config.source, dict):
            return DatabaseIOAdapter().create_provider(config, is_async)
        raise ValueError(f"Unsupported source type: {type(config.source)}")
