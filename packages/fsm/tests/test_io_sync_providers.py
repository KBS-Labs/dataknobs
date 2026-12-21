"""Tests for synchronous I/O provider implementations.

SyncDatabaseProvider runs against SQLite; SyncHTTPProvider against a real local
server (``scripted_http_server``), so every request goes through ``requests``.
"""

import os
import socket
import sqlite3
import tempfile
import time

import pytest
import requests

from dataknobs_fsm.io.base import IOConfig, IOMode
from dataknobs_fsm.io.adapters import (
    SyncDatabaseProvider,
    SyncHTTPProvider,
    DatabaseIOAdapter,
    HTTPIOAdapter,
)


class TestSyncDatabaseProvider:
    """Test the SyncDatabaseProvider class."""

    def test_provider_initialization(self):
        """Test SyncDatabaseProvider initialization."""
        config = IOConfig(source="test.db", format="sqlite", mode=IOMode.WRITE)

        provider = SyncDatabaseProvider(config)

        assert provider.config == config
        assert provider.db is None
        assert provider._is_open is False
        assert provider.adapter is not None

    def test_provider_open_memory_database(self):
        """Test opening in-memory database."""
        config = IOConfig(source=":memory:", format="sqlite", mode=IOMode.WRITE)

        provider = SyncDatabaseProvider(config)
        provider.open()

        assert provider.db is not None
        assert provider._is_open is True
        assert isinstance(provider.db, sqlite3.Connection)

        # Verify row factory is set
        cursor = provider.db.execute("SELECT 1 as test")
        row = cursor.fetchone()
        assert dict(row)["test"] == 1

        provider.close()

    def test_provider_open_file_database(self):
        """Test opening file-based database."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
            db_path = tmp.name

        try:
            config = IOConfig(mode=IOMode.WRITE, format="sqlite", source=db_path)

            provider = SyncDatabaseProvider(config)
            provider.open()

            assert provider.db is not None
            assert provider._is_open is True
            assert os.path.exists(db_path)

            provider.close()
        finally:
            if os.path.exists(db_path):
                os.unlink(db_path)

    def test_provider_close(self):
        """Test closing database connection."""
        config = IOConfig(source=":memory:", format="sqlite", mode=IOMode.WRITE)

        provider = SyncDatabaseProvider(config)
        provider.open()
        assert provider._is_open is True

        provider.close()
        assert provider._is_open is False

        # Verify connection is closed
        with pytest.raises(sqlite3.ProgrammingError):
            provider.db.execute("SELECT 1")

    def test_provider_validate_connection(self):
        """Test validating database connection."""
        config = IOConfig(source=":memory:", format="sqlite", mode=IOMode.WRITE)

        provider = SyncDatabaseProvider(config)

        # Should be invalid before opening
        assert provider.validate() is False

        provider.open()
        # Should be valid after opening
        assert provider.validate() is True

        provider.close()
        # Should be invalid after closing
        assert provider.validate() is False

    def test_provider_read_basic(self):
        """Test basic read operation."""
        config = IOConfig(source=":memory:", format="sqlite", mode=IOMode.WRITE)

        provider = SyncDatabaseProvider(config)
        provider.open()

        # Create test table and data
        provider.db.execute("CREATE TABLE data (id INTEGER, name TEXT)")
        provider.db.execute("INSERT INTO data VALUES (1, 'test1')")
        provider.db.execute("INSERT INTO data VALUES (2, 'test2')")
        provider.db.commit()

        # Read data
        results = provider.read("SELECT * FROM data")

        assert len(results) == 2
        assert results[0] == {"id": 1, "name": "test1"}
        assert results[1] == {"id": 2, "name": "test2"}

        provider.close()

    def test_provider_read_auto_open(self):
        """Test read automatically opens connection."""
        config = IOConfig(source=":memory:", format="sqlite", mode=IOMode.WRITE)

        provider = SyncDatabaseProvider(config)
        # Don't explicitly open

        # Create table first
        provider.open()
        provider.db.execute("CREATE TABLE data (id INTEGER)")
        provider.db.execute("INSERT INTO data VALUES (1)")
        provider.db.commit()

        # Now test auto-open on read
        results = provider.read("SELECT * FROM data")

        assert provider._is_open is True
        assert len(results) == 1

        provider.close()

    def test_provider_write_single_dict(self):
        """Test writing single dictionary."""
        config = IOConfig(source=":memory:", format="sqlite", mode=IOMode.WRITE)

        provider = SyncDatabaseProvider(config)
        provider.open()

        # Create table
        provider.db.execute("CREATE TABLE data (id INTEGER, name TEXT)")
        provider.db.commit()

        # Write single dict
        provider.write({"id": 1, "name": "test"}, table="data")

        # Verify data was written
        cursor = provider.db.execute("SELECT * FROM data")
        rows = cursor.fetchall()

        assert len(rows) == 1
        assert dict(rows[0]) == {"id": 1, "name": "test"}

        provider.close()

    def test_provider_write_multiple_dicts(self):
        """Test writing multiple dictionaries."""
        config = IOConfig(source=":memory:", format="sqlite", mode=IOMode.WRITE)

        provider = SyncDatabaseProvider(config)
        provider.open()

        # Create table
        provider.db.execute("CREATE TABLE data (id INTEGER, name TEXT)")
        provider.db.commit()

        # Write multiple dicts
        data = [{"id": 1, "name": "test1"}, {"id": 2, "name": "test2"}]
        provider.write(data, table="data")

        # Verify data was written
        cursor = provider.db.execute("SELECT * FROM data ORDER BY id")
        rows = cursor.fetchall()

        assert len(rows) == 2
        assert dict(rows[0]) == {"id": 1, "name": "test1"}
        assert dict(rows[1]) == {"id": 2, "name": "test2"}

        provider.close()

    def test_provider_stream_read(self):
        """Test streaming read from database."""
        config = IOConfig(source=":memory:", format="sqlite", mode=IOMode.WRITE)

        provider = SyncDatabaseProvider(config)
        provider.open()

        # Create test data
        provider.db.execute("CREATE TABLE data (id INTEGER, value TEXT)")
        for i in range(5):
            provider.db.execute(f"INSERT INTO data VALUES ({i}, 'value{i}')")
        provider.db.commit()

        # Stream read
        results = list(provider.stream_read("SELECT * FROM data ORDER BY id"))

        assert len(results) == 5
        for i, row in enumerate(results):
            assert row == {"id": i, "value": f"value{i}"}

        provider.close()

    def test_provider_stream_write(self):
        """Test streaming write to database."""
        config = IOConfig(source=":memory:", format="sqlite", mode=IOMode.WRITE)

        provider = SyncDatabaseProvider(config)
        provider.open()

        # Create table
        provider.db.execute("CREATE TABLE data (id INTEGER, value TEXT)")
        provider.db.commit()

        # Stream write
        def data_generator():
            for i in range(3):
                yield {"id": i, "value": f"value{i}"}

        provider.stream_write(data_generator(), table="data")

        # Verify data was written
        cursor = provider.db.execute("SELECT * FROM data ORDER BY id")
        rows = cursor.fetchall()

        assert len(rows) == 3
        for i, row in enumerate(rows):
            assert dict(row) == {"id": i, "value": f"value{i}"}

        provider.close()

    def test_provider_batch_operations(self):
        """Test batch read/write operations."""
        config = IOConfig(mode=IOMode.WRITE, format="sqlite", source=":memory:", batch_size=2)

        provider = SyncDatabaseProvider(config)
        provider.open()

        # Create table
        provider.db.execute("CREATE TABLE data (id INTEGER, value TEXT)")
        provider.db.commit()

        # Batch write - create batches manually
        data = [{"id": i, "value": f"v{i}"} for i in range(5)]
        batch_size = 2
        batches = [data[i : i + batch_size] for i in range(0, len(data), batch_size)]

        # Use batch_write with an iterator
        provider.batch_write(iter(batches), table="data")

        # Verify all data was written
        cursor = provider.db.execute("SELECT COUNT(*) as count FROM data")
        count = dict(cursor.fetchone())["count"]
        assert count == 5

        # Test batch_read
        results = list(provider.batch_read("SELECT * FROM data ORDER BY id", batch_size=2))
        assert len(results) == 3  # ceil(5/2) = 3 batches
        assert len(results[0]) == 2  # First batch has 2 items
        assert len(results[1]) == 2  # Second batch has 2 items
        assert len(results[2]) == 1  # Last batch has 1 item

        provider.close()


def _closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class TestSyncHTTPProvider:
    """Test SyncHTTPProvider against a real local server."""

    def test_provider_initialization(self):
        """Test SyncHTTPProvider initialization."""
        config = IOConfig(source="http://api.test.com/data", format="json", mode=IOMode.READ)

        provider = SyncHTTPProvider(config)

        assert provider.config == config
        assert provider.session is None
        assert provider._is_open is False
        assert provider.adapter is not None

    def test_provider_open_sends_the_configured_headers(self, scripted_http_server):
        scripted_http_server.answer("GET", "/", json={})
        config = IOConfig(
            mode=IOMode.READ,
            format="json",
            source=scripted_http_server.url + "/",
            headers={"Authorization": "Bearer token"},
        )

        provider = SyncHTTPProvider(config)
        provider.open()
        provider.read()

        assert provider._is_open is True
        assert isinstance(provider.session, requests.Session)
        assert scripted_http_server.last.headers["Authorization"] == "Bearer token"

    def test_provider_close_releases_its_connections(self, scripted_http_server):
        scripted_http_server.answer("GET", "/", json={})
        config = IOConfig(mode=IOMode.READ, format="json", source=scripted_http_server.url + "/")

        provider = SyncHTTPProvider(config)
        provider.read()
        pools = provider.session.get_adapter(config.source).poolmanager.pools
        assert len(pools) == 1
        provider.close()

        assert provider._is_open is False
        assert len(pools) == 0

    def test_provider_validate(self, scripted_http_server):
        """A HEAD answered below 400 is valid; an error or no server is not."""
        scripted_http_server.answer("HEAD", "/")
        config = IOConfig(
            mode=IOMode.READ, format="json", source=scripted_http_server.url + "/", timeout=10
        )

        provider = SyncHTTPProvider(config)
        provider.open()

        assert provider.validate() is True
        assert scripted_http_server.last.method == "HEAD"

        scripted_http_server.answer("HEAD", "/", status=404)
        assert provider.validate() is False

        provider.config = IOConfig(
            mode=IOMode.READ, format="json", source=f"http://127.0.0.1:{_closed_port()}/"
        )
        assert provider.validate() is False

    @pytest.mark.parametrize(
        "call",
        [
            lambda provider: provider.read(),
            lambda provider: provider.write({"id": 1}),
            lambda provider: list(provider.stream_read()),
        ],
        ids=["read", "write", "stream_read"],
    )
    def test_a_request_gives_up_after_the_configured_timeout(self, scripted_http_server, call):
        scripted_http_server.answer("*", "/", json={}, delay=5)
        config = IOConfig(
            mode=IOMode.READ, format="json", source=scripted_http_server.url + "/", timeout=0.2
        )
        provider = SyncHTTPProvider(config)
        provider.open()

        with pytest.raises(requests.Timeout):
            call(provider)
        provider.close()

    def test_a_server_slower_than_the_timeout_is_not_valid(self, scripted_http_server):
        scripted_http_server.answer("HEAD", "/", delay=5)
        config = IOConfig(
            mode=IOMode.READ, format="json", source=scripted_http_server.url + "/", timeout=0.2
        )
        provider = SyncHTTPProvider(config)
        provider.open()

        started = time.monotonic()
        assert provider.validate() is False
        assert time.monotonic() - started < 2
        provider.close()

    def test_a_provider_never_opened_is_not_valid(self, scripted_http_server):
        scripted_http_server.answer("HEAD", "/")
        config = IOConfig(mode=IOMode.READ, format="json", source=scripted_http_server.url + "/")

        assert SyncHTTPProvider(config).validate() is False
        assert scripted_http_server.requests == []

    def test_provider_read_json(self, scripted_http_server):
        """Test reading JSON data from HTTP endpoint."""
        scripted_http_server.answer("GET", "/data", json={"key": "value"})
        config = IOConfig(
            mode=IOMode.READ, format="json", source=scripted_http_server.url + "/data"
        )

        provider = SyncHTTPProvider(config)
        result = provider.read()

        assert result == {"key": "value"}
        assert provider._is_open is True
        assert len(scripted_http_server.requests_to("/data", "GET")) == 1

    def test_provider_read_text(self, scripted_http_server):
        """Test reading text data from HTTP endpoint."""
        scripted_http_server.answer(
            "GET", "/data", body="Plain text response", headers={"Content-Type": "text/plain"}
        )
        config = IOConfig(
            mode=IOMode.READ, format="json", source=scripted_http_server.url + "/data"
        )

        provider = SyncHTTPProvider(config)

        assert provider.read() == "Plain text response"

    def test_provider_write(self, scripted_http_server):
        """Test writing data to HTTP endpoint."""
        scripted_http_server.answer("POST", "/data", status=201)
        config = IOConfig(
            mode=IOMode.READ, format="json", source=scripted_http_server.url + "/data"
        )

        provider = SyncHTTPProvider(config)
        provider.write({"key": "value"})

        (sent,) = scripted_http_server.requests_to("/data", "POST")
        assert sent.json() == {"key": "value"}

    def test_provider_stream_read(self, scripted_http_server):
        """Test streaming read from HTTP endpoint; blank lines are skipped."""
        scripted_http_server.answer(
            "GET",
            "/stream",
            chunks=[
                '{"id": 1, "value": "test1"}\n',
                '{"id": 2, "value": "test2"}\n\n',
                '{"id": 3, "value": "test3"}\n',
            ],
        )
        config = IOConfig(
            mode=IOMode.READ, format="json", source=scripted_http_server.url + "/stream"
        )

        provider = SyncHTTPProvider(config)
        results = list(provider.stream_read())

        assert results == [
            {"id": 1, "value": "test1"},
            {"id": 2, "value": "test2"},
            {"id": 3, "value": "test3"},
        ]

    def test_provider_stream_read_text(self, scripted_http_server):
        """Test streaming non-JSON text from HTTP endpoint."""
        scripted_http_server.answer(
            "GET", "/stream", chunks=["plain text line 1\n", "plain text line 2\n"]
        )
        config = IOConfig(
            mode=IOMode.READ, format="json", source=scripted_http_server.url + "/stream"
        )

        provider = SyncHTTPProvider(config)

        assert list(provider.stream_read()) == ["plain text line 1", "plain text line 2"]

    def test_provider_stream_write(self, scripted_http_server):
        """Test streaming write to HTTP endpoint: one POST per item."""
        scripted_http_server.answer("POST", "/stream")
        config = IOConfig(
            mode=IOMode.READ, format="json", source=scripted_http_server.url + "/stream"
        )

        provider = SyncHTTPProvider(config)
        provider.stream_write({"id": i, "value": f"value{i}"} for i in range(3))

        sent = scripted_http_server.requests_to("/stream", "POST")
        assert [r.json() for r in sent] == [{"id": i, "value": f"value{i}"} for i in range(3)]

    def test_provider_batch_operations(self, scripted_http_server):
        """Batches are written one POST each, and read page by page until empty."""
        server = scripted_http_server
        server.answer("POST", "/batch")
        server.answer("GET", "/batch?page=0&limit=2", json=[{"id": 0}, {"id": 1}])
        server.answer("GET", "/batch?page=1&limit=2", json=[{"id": 2}, {"id": 3}])
        server.answer("GET", "/batch?page=2&limit=2", json=[])
        config = IOConfig(
            mode=IOMode.WRITE, format="json", source=server.url + "/batch", batch_size=2
        )
        provider = SyncHTTPProvider(config)

        data = [{"id": i} for i in range(5)]
        provider.batch_write(iter([data[i : i + 2] for i in range(0, len(data), 2)]))

        sent = server.requests_to("/batch", "POST")
        assert [r.json() for r in sent] == [data[0:2], data[2:4], data[4:5]]

        results = list(provider.batch_read(batch_size=2))

        assert results == [[{"id": 0}, {"id": 1}], [{"id": 2}, {"id": 3}]]
        pages = [r.query["page"] for r in server.requests_to("/batch", "GET")]
        assert pages == [["0"], ["1"], ["2"]]


class TestProviderCreation:
    """Test creating sync providers via factory."""

    def test_create_sync_database_provider(self):
        """Test creating sync database provider."""
        config = IOConfig(source="test.db", format="sqlite", mode=IOMode.WRITE)

        adapter = DatabaseIOAdapter()
        provider = adapter.create_provider(config, is_async=False)

        assert isinstance(provider, SyncDatabaseProvider)
        assert provider.config == config

    def test_create_sync_http_provider(self):
        """Test creating sync HTTP provider."""
        config = IOConfig(mode=IOMode.READ, format="json", source="http://api.test.com")

        adapter = HTTPIOAdapter()
        provider = adapter.create_provider(config, is_async=False)

        assert isinstance(provider, SyncHTTPProvider)
        assert provider.config == config


class TestErrorHandling:
    """Test error handling in sync providers."""

    def test_database_provider_invalid_query(self):
        """Test database provider with invalid query."""
        config = IOConfig(source=":memory:", format="sqlite", mode=IOMode.WRITE)

        provider = SyncDatabaseProvider(config)
        provider.open()

        # Invalid SQL should raise exception
        with pytest.raises(sqlite3.OperationalError):
            provider.read("SELECT * FROM nonexistent_table")

        provider.close()

    def test_http_provider_connection_error(self):
        """A server that is not there raises the client's connection error."""
        config = IOConfig(
            mode=IOMode.READ, format="json", source=f"http://127.0.0.1:{_closed_port()}/"
        )

        provider = SyncHTTPProvider(config)

        with pytest.raises(requests.ConnectionError):
            provider.read()

    def test_http_provider_status_error(self, scripted_http_server):
        """An error status is raised."""
        scripted_http_server.answer("GET", "/", status=404)
        config = IOConfig(mode=IOMode.READ, format="json", source=scripted_http_server.url + "/")

        provider = SyncHTTPProvider(config)

        with pytest.raises(requests.HTTPError, match="404"):
            provider.read()
