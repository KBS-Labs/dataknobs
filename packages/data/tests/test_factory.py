"""Test backend factory functionality."""

import pytest
import tempfile
import os
import uuid

from dataknobs_common.testing import requires_localstack
from dataknobs_config import Config
from dataknobs_data import DatabaseFactory, database_factory
from dataknobs_data.backends.memory import SyncMemoryDatabase
from dataknobs_data.backends.file import SyncFileDatabase
from dataknobs_data.backends.s3 import SyncS3Database
from dataknobs_data import Record


@pytest.fixture
def s3_config(make_localstack_s3_bucket):
    """A LocalStack bucket's config, with a key prefix of this test's own."""
    for config in make_localstack_s3_bucket("dataknobs-factory"):
        yield {**config, "prefix": f"factory-{uuid.uuid4().hex[:10]}/"}


class TestDatabaseFactory:
    """Test the DatabaseFactory class."""

    def test_create_memory_backend(self):
        """Test creating memory backend via factory."""
        factory = DatabaseFactory()

        db = factory.create(backend="memory")
        assert isinstance(db, SyncMemoryDatabase)

        # Test it works
        record = Record({"test": "value"})
        record_id = db.create(record)
        assert db.read(record_id) is not None

    def test_create_file_backend(self):
        """Test creating file backend via factory."""
        factory = DatabaseFactory()

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            filepath = f.name

        try:
            db = factory.create(backend="file", path=filepath, format="json")
            assert isinstance(db, SyncFileDatabase)

            # Test it works
            record = Record({"test": "file"})
            record_id = db.create(record)
            assert db.read(record_id) is not None
        finally:
            if os.path.exists(filepath):
                os.unlink(filepath)

    @requires_localstack
    def test_create_s3_backend(self, s3_config):
        """The factory builds an S3 database that stores and reads back."""
        factory = DatabaseFactory()

        db = factory.create(backend="s3", **s3_config)
        db.connect()
        try:
            assert isinstance(db, SyncS3Database)
            record_id = db.create(Record({"name": "stored"}))
            assert db.read(record_id).get_value("name") == "stored"
        finally:
            db.clear()
            db.close()

    def test_backend_aliases(self):
        """Test that backend aliases work."""
        factory = DatabaseFactory()

        # Memory aliases
        for alias in ["memory", "mem"]:
            db = factory.create(backend=alias)
            assert isinstance(db, SyncMemoryDatabase)

    def test_unknown_backend_error(self):
        """Test that unknown backend raises error."""
        factory = DatabaseFactory()

        with pytest.raises(ValueError, match="Unknown backend type: invalid"):
            factory.create(backend="invalid")

    def test_get_backend_info(self):
        """Test getting backend information."""
        factory = DatabaseFactory()

        # Get info for known backend
        info = factory.get_backend_info("memory")
        assert "description" in info
        assert "persistent" in info
        assert info["persistent"] is False

        # Get info for unknown backend
        info = factory.get_backend_info("unknown")
        assert "error" in info


class TestFactoryWithConfig:
    """Test factory integration with Config class."""

    def test_factory_registration(self):
        """Test registering factory with Config."""
        config = Config()

        # Register the factory
        config.register_factory("database", database_factory)

        # Load configuration using factory
        config.load(
            {"databases": [{"name": "test_db", "factory": "database", "backend": "memory"}]}
        )

        # Get instance through factory
        db = config.get_instance("databases", "test_db")
        assert isinstance(db, SyncMemoryDatabase)

    @requires_localstack
    def test_factory_with_environment_variables(self, monkeypatch, s3_config):
        """Test factory with environment variable substitution."""
        monkeypatch.setenv("DB_BACKEND", "s3")
        monkeypatch.setenv("S3_BUCKET", s3_config["bucket"])
        monkeypatch.setenv("S3_PREFIX", s3_config["prefix"])
        connection = {k: v for k, v in s3_config.items() if k not in ("bucket", "prefix")}

        config = Config()
        config.register_factory("database", database_factory)

        config.load(
            {
                "databases": [
                    {
                        "name": "env_db",
                        "factory": "database",
                        "backend": "${DB_BACKEND}",
                        "bucket": "${S3_BUCKET}",
                        "prefix": "${S3_PREFIX}",
                        **connection,
                    }
                ]
            }
        )

        db = config.get_instance("databases", "env_db")
        db.connect()
        try:
            assert isinstance(db, SyncS3Database)
            assert db.bucket == s3_config["bucket"]
            assert db.prefix == s3_config["prefix"]
            assert db.read(db.create(Record({"name": "env"}))).get_value("name") == "env"
        finally:
            db.clear()
            db.close()

    def test_multiple_backends_from_factory(self):
        """Test creating multiple backends from factory."""
        config = Config()
        config.register_factory("database", database_factory)

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            filepath = f.name

        try:
            config.load(
                {
                    "databases": [
                        {"name": "memory_db", "factory": "database", "backend": "memory"},
                        {
                            "name": "file_db",
                            "factory": "database",
                            "backend": "file",
                            "path": filepath,
                            "format": "json",
                        },
                    ]
                }
            )

            # Get both databases
            memory_db = config.get_instance("databases", "memory_db")
            file_db = config.get_instance("databases", "file_db")

            assert isinstance(memory_db, SyncMemoryDatabase)
            assert isinstance(file_db, SyncFileDatabase)

            # Test they work independently
            rec1 = Record({"type": "memory"})
            rec2 = Record({"type": "file"})

            id1 = memory_db.create(rec1)
            id2 = file_db.create(rec2)

            assert memory_db.read(id1).get_value("type") == "memory"
            assert file_db.read(id2).get_value("type") == "file"

        finally:
            if os.path.exists(filepath):
                os.unlink(filepath)


class TestFactoryEdgeCases:
    """Test edge cases and error handling."""

    def test_missing_backend_parameter(self):
        """Test that missing backend defaults to memory."""
        factory = DatabaseFactory()

        db = factory.create()  # No backend specified
        assert isinstance(db, SyncMemoryDatabase)

    # The missing-dependency error is covered in test_backend_availability.py
    # (`test_selecting_it_says_what_to_install_rather_than_reporting_a_typo`),
    # against a registry built with the driver genuinely absent. What stood
    # here patched `factory.create` and asserted on the message the patch had
    # just been told to raise -- a string that appears nowhere in any package
    # source, then or now.

    def test_factory_singleton(self):
        """Test that database_factory is a singleton."""
        from dataknobs_data import database_factory as factory1
        from dataknobs_data import database_factory as factory2

        assert factory1 is factory2
