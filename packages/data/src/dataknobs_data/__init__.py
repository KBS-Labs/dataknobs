# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""DataKnobs Data Package - Unified data abstraction layer.

The `dataknobs-data` package provides a unified interface for working with various
database backends, including SQLite, PostgreSQL, Elasticsearch, and S3. It offers
structured data storage, querying, validation, migration, and vector search capabilities.

Modules:
    database: Core Database classes (SyncDatabase, AsyncDatabase) providing the main API
    records: Record class for structured data with fields and metadata
    fields: Field types and definitions for data validation
    schema: Database schema definitions and field schemas
    query: Query building with filters, operators, and sorting
    query_logic: Complex boolean logic queries with AND/OR/NOT operators
    factory: Database factory functions for creating database instances
    streaming: Streaming operations for large-scale data processing
    validation: Data validation with schemas and constraints
    migration: Data migration tools for moving between backends
    exceptions: Custom exceptions for error handling

Quick Examples:

    Create and query a database:

    ```python
    from dataknobs_data import database_factory, Record, Query, Operator, Filter

    # Create an in-memory database. Naming the backend explicitly is what
    # distinguishes choosing it from ending up with it: a config that names
    # none still gets "memory", and says so at WARNING.
    db = database_factory.create(backend="memory")
    db.connect()

    # Add records
    db.create(Record({"name": "Alice", "age": 30}))
    db.create(Record({"name": "Bob", "age": 25}))

    # Query with filters
    query = Query(filters=[Filter("age", Operator.GT, 25)])
    results = db.search(query)
    print([record.data for record in results])  # [{'name': 'Alice', 'age': 30}]
    ```

    Use schemas for validation:

    ```python
    from dataknobs_data import database_factory, Record, FieldType
    from dataknobs_data.schema import DatabaseSchema

    # Define schema
    schema = DatabaseSchema.create(
        name=FieldType.STRING,
        age=FieldType.INTEGER,
        email=FieldType.STRING
    )

    # Create database with schema
    db = database_factory.create(backend="memory", schema=schema)
    db.connect()
    db.create(Record({"name": "Alice", "age": 30, "email": "alice@example.com"}))
    ```

    Stream large datasets:

    ```python
    from dataknobs_data import database_factory, StreamConfig

    db = database_factory.create(backend="sqlite", path="large_data.db")
    db.connect()

    # Stream records, read in batches of the configured size
    config = StreamConfig(batch_size=100)
    for record in db.stream_read(config=config):
        process(record)
    ```

Design Philosophy:

    1. **Backend Agnostic** - Write once, deploy anywhere with multiple backend support
    2. **Type Safe** - Strong typing with schema validation and field type checking
    3. **Async Ready** - Full async/await support for high-performance applications
    4. **Composable** - Mix and match features like validation, migration, and vector search

Installation:

    ```bash
    pip install dataknobs-data
    ```

For detailed documentation, see the individual module docstrings and the online
documentation at https://docs.kbs-labs.com/dataknobs
"""

# Import validation and migration modules
from . import migration, validation
from .database import AsyncDatabase, SyncDatabase
from .exceptions import (
    BackendNotFoundError,
    ConcurrencyError,
    ConfigurationError,
    DatabaseConnectionError,
    DatabaseOperationError,
    DataknobsDataError,
    DuplicateRecordError,
    FieldTypeError,
    MigrationError,
    QueryError,
    RecordNotFoundError,
    RecordValidationError,
    SerializationError,
    TransactionError,
)
from .backend_selection import (
    DEFAULT_BACKEND,
    available_backends,
    backend_available,
    backend_info,
    build_backend,
    is_default_backend,
    module_installed,
    normalize_backend,
    register_backend,
    select_backend,
)
from .factory import AsyncDatabaseFactory, DatabaseFactory, async_database_factory, database_factory

# Import core modules
from .fields import Field, FieldType, VectorField
from .query import (
    RESERVED_KEY_FIELD,
    Filter,
    Operator,
    Query,
    SortOrder,
    SortSpec,
    coerce_operator,
    coerce_sort_order,
    is_storage_key_field,
    queried_value,
    resolve_field_path,
)
from .query_logic import (
    ComplexQuery,
    Condition,
    FilterCondition,
    LogicCondition,
    LogicOperator,
    QueryBuilder,
)
from .records import Record
from .backends.sql_types import NAIVE_TIME, ZONED_INSTANT, SqlType, sql_types
from .schema import NATIVE_FIELD_KEYS, SQL_TYPE_KEY
from .allocation import DEFAULT_MAX_ATTEMPTS, allocate, allocate_sync
from .dedup import DedupChecker, DedupConfig, DedupResult, SimilarItem
from .keyed_store import AsyncKeyedRecordStore, SyncKeyedRecordStore
from .streaming import ConflictPolicy, StreamConfig, StreamProcessor, StreamResult
from .transactions import VALID_TRANSACTION_POLICIES, BufferedTransaction
from .user import (
    SECTION_DELETED_TOPIC,
    SECTION_WRITTEN_TOPIC,
    AsyncUserStateStore,
    SectionKind,
    SectionMigrator,
    Sensitivity,
    UserStateSectionSpec,
    UserStateStore,
    UserStateStoreConfig,
    register_section_migrator,
    section_migrators,
)

__version__ = "0.11.0"

__all__ = [
    # Per-user state coordinator
    "AsyncUserStateStore",
    "UserStateStore",
    "UserStateStoreConfig",
    "UserStateSectionSpec",
    "SectionKind",
    "SectionMigrator",
    "Sensitivity",
    "SECTION_DELETED_TOPIC",
    "SECTION_WRITTEN_TOPIC",
    "register_section_migrator",
    "section_migrators",
    # Core classes
    "AsyncDatabase",
    "SyncDatabase",
    "Record",
    "Field",
    "FieldType",
    "VectorField",
    "Query",
    "Filter",
    "Operator",
    "SortOrder",
    "SortSpec",
    "RESERVED_KEY_FIELD",
    "coerce_operator",
    "coerce_sort_order",
    "is_storage_key_field",
    "queried_value",
    "resolve_field_path",
    # SQL types a native table's column can declare
    "SQL_TYPE_KEY",
    "NATIVE_FIELD_KEYS",
    "SqlType",
    "sql_types",
    "NAIVE_TIME",
    "ZONED_INSTANT",
    # Allocation
    "DEFAULT_MAX_ATTEMPTS",
    "allocate",
    "allocate_sync",
    # Boolean logic
    "ComplexQuery",
    "QueryBuilder",
    "LogicOperator",
    "Condition",
    "FilterCondition",
    "LogicCondition",
    # Dedup
    "DedupChecker",
    "DedupConfig",
    "DedupResult",
    "SimilarItem",
    # Keyed record store
    "AsyncKeyedRecordStore",
    "SyncKeyedRecordStore",
    # Streaming
    "StreamConfig",
    "StreamResult",
    "StreamProcessor",
    "ConflictPolicy",
    # Transactions
    "BufferedTransaction",
    "VALID_TRANSACTION_POLICIES",
    # Factory
    "DatabaseFactory",
    "AsyncDatabaseFactory",
    "database_factory",
    "async_database_factory",
    # Backend selection — the same helpers the factories above use, for a
    # consumer holding a PluginRegistry of their own backends.
    "DEFAULT_BACKEND",
    "available_backends",
    "backend_available",
    "backend_info",
    "build_backend",
    "is_default_backend",
    "module_installed",
    "normalize_backend",
    "register_backend",
    "select_backend",
    # Validation and Migration modules
    "validation",
    "migration",
    # Exceptions
    "DataknobsDataError",
    "RecordNotFoundError",
    "DuplicateRecordError",
    "RecordValidationError",
    "FieldTypeError",
    "DatabaseConnectionError",
    "DatabaseOperationError",
    "QueryError",
    "SerializationError",
    "BackendNotFoundError",
    "ConfigurationError",
    "ConcurrencyError",
    "TransactionError",
    "MigrationError",
]
