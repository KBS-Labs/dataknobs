# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""MemoryBank — typed collection of structured records for wizard data collection.

MemoryBank is a sibling to the existing ``Memory`` ABC (cross-conversation
recall), not a replacement.  It manages *lists* of structured records
(ingredients, contacts, configuration items) collected during a wizard flow.

Banks are managed by ``WizardReasoning`` and backed by ``SyncDatabase`` /
``AsyncDatabase`` from dataknobs-data.

Example:
    >>> from dataknobs_data.backends.memory import SyncMemoryDatabase
    >>> bank = MemoryBank("ingredients", schema={"required": ["name"]},
    ...                   db=SyncMemoryDatabase())
    >>> record_id = bank.add({"name": "flour", "amount": "2 cups"})
    >>> bank.count()
    1
    >>> bank.get(record_id).data["name"]
    'flour'
"""

from __future__ import annotations

import logging
import time
import uuid
import warnings
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping
from copy import copy
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from dataknobs_common.exceptions import ConfigurationError
from dataknobs_common.lifecycle import close_if_owned, close_if_owned_sync
from dataknobs_data import AsyncDatabase, Filter, Operator, Query, Record, SyncDatabase

from .buffered import BufferedDatabase

logger = logging.getLogger(__name__)

PRIVATE_SCOPE = "private"
"""A bank reads only its own owner's records."""

SHARED_SCOPE = "shared"
"""A bank reads every record its database holds, whoever owns it."""

BANK_SCOPES = (PRIVATE_SCOPE, SHARED_SCOPE)

_OWNER_FIELD = "metadata.owner"
"""Where a query finds whose a stored record is."""

DUPLICATE_STRATEGIES = ("allow", "reject", "merge")
"""What a bank can do with a record it already has."""

BankDatabaseFactory = Callable[[str, dict[str, Any]], tuple[SyncDatabase, str]]
"""Opens one bank's database: ``(bank_name, config) -> (database, storage_mode)``."""


def _unix_time(stamp: float | str | datetime | None) -> float:
    """A stored stamp as a Unix time, 0.0 when there is none.

    The bank writes Unix times, and a database may replace them with its own:
    the S3 backends stamp ISO 8601 text. Text with no offset is UTC.

    Raises:
        ValueError: ``stamp`` is text that is not an ISO 8601 time.
    """
    if stamp is None:
        return 0.0
    if isinstance(stamp, str):
        stamp = datetime.fromisoformat(stamp)
    if isinstance(stamp, datetime):
        aware = stamp if stamp.tzinfo is not None else stamp.replace(tzinfo=UTC)
        return aware.timestamp()
    return float(stamp)


def configured_duplicate_strategy(config: Mapping[str, Any]) -> Any:
    """The duplicate strategy a bank's configuration names, ``"allow"`` without one.

    Written flat (``duplicate_strategy``) or as ``duplicate_detection.strategy``.
    """
    nested = config.get("duplicate_detection") or {}
    return config.get("duplicate_strategy") or nested.get("strategy") or "allow"


def duplicate_settings_problem(config: Mapping[str, Any]) -> str | None:
    """What is wrong with a bank configuration's duplicate settings, if anything."""
    nested = config.get("duplicate_detection") or {}
    if not isinstance(nested, Mapping):
        return (
            f"duplicate_detection is a mapping with a 'strategy' and 'match_fields', got {nested!r}"
        )
    return _strategy_problem(configured_duplicate_strategy(config))


def _strategy_problem(strategy: Any) -> str | None:
    if strategy in DUPLICATE_STRATEGIES:
        return None
    return (
        f"unknown duplicate_strategy {strategy!r}; "
        f"expected one of: {', '.join(DUPLICATE_STRATEGIES)}"
    )


@dataclass
class BankRecord:
    """Single record in a MemoryBank with provenance metadata.

    Attributes:
        record_id: Unique identifier (12-char hex).
        data: Field values for this record.
        source_stage: Wizard stage that originally created this record.
        source_node_id: Conversation node that created this record. ``None``
            when it is not anchored to one.
        created_at: Unix timestamp of creation.
        updated_at: Unix timestamp of last modification.
        modified_in_stage: Wizard stage that last modified this record.
            Empty string means never modified after creation.
        owner: Whose record this is, for a bank that was given an owner.
            ``None`` when nothing says.
    """

    record_id: str
    data: dict[str, Any]
    source_stage: str = ""
    source_node_id: str | None = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    modified_in_stage: str | None = None
    owner: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict, with ``owner`` only when there is one."""
        stored = {
            "record_id": self.record_id,
            "data": dict(self.data),
            "source_stage": self.source_stage,
            "source_node_id": self.source_node_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "modified_in_stage": self.modified_in_stage,
        }
        if self.owner is not None:
            stored["owner"] = self.owner
        return stored

    @classmethod
    def from_dict(cls, d: dict[str, Any], *, strict: bool = True) -> BankRecord:
        """Deserialize from a plain dict.

        Args:
            d: Serialized record dict (from ``to_dict()``).
            strict: When ``True`` (default), raise ``ValueError`` if
                ``created_at`` or ``updated_at`` is missing.  When
                ``False``, fall back to ``time.time()`` for missing
                timestamps (legacy data migration).
        """
        if strict:
            missing = [f for f in ("created_at", "updated_at") if f not in d]
            if missing:
                raise ValueError(
                    f"BankRecord.from_dict(): missing required timestamp fields: {missing}"
                )
        return cls(
            record_id=d["record_id"],
            data=dict(d.get("data", {})),
            source_stage=d.get("source_stage", ""),
            source_node_id=d.get("source_node_id", ""),
            created_at=_unix_time(d.get("created_at", time.time())),
            updated_at=_unix_time(d.get("updated_at", time.time())),
            modified_in_stage=d.get("modified_in_stage"),
            owner=d.get("owner"),
        )


# =====================================================================
# Lifecycle hook types
# =====================================================================

BankHook = Callable[[BankRecord], None]
"""Sync lifecycle hook — called after a successful bank operation."""

AsyncBankHook = Callable[[BankRecord], Awaitable[None]]
"""Async lifecycle hook — called after a successful async bank operation."""


# =====================================================================
# Protocols
# =====================================================================


@runtime_checkable
class SyncBankProtocol(Protocol):
    """Protocol for synchronous memory bank implementations.

    Defines the public interface shared by ``MemoryBank`` and
    ``EmptyBankProxy``.  Use this for type annotations when the
    concrete class doesn't matter.

    Implementations:
        - ``MemoryBank`` — full implementation backed by ``SyncDatabase``
        - ``EmptyBankProxy`` — null-object returning safe defaults
    """

    @property
    def name(self) -> str: ...

    @property
    def schema(self) -> dict[str, Any]: ...

    @property
    def match_fields(self) -> list[str] | None: ...

    def add(
        self,
        data: dict[str, Any],
        source_stage: str = "",
        source_node_id: str = "",
    ) -> str: ...

    def get(self, record_id: str) -> BankRecord | None: ...

    def update(
        self,
        record_id: str,
        data: dict[str, Any],
        modified_in_stage: str = "",
    ) -> bool: ...

    def remove(self, record_id: str) -> bool: ...

    def count(self) -> int: ...

    def all(self) -> list[BankRecord]: ...

    def clear(self) -> None: ...

    def find(self, **field_values: Any) -> list[BankRecord]: ...

    def to_dict(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


@runtime_checkable
class AsyncBankProtocol(Protocol):
    """Protocol for asynchronous memory bank implementations.

    Defines the public interface for ``AsyncMemoryBank``.

    Implementations:
        - ``AsyncMemoryBank`` — full implementation backed by
          ``AsyncDatabase``
    """

    @property
    def name(self) -> str: ...

    @property
    def schema(self) -> dict[str, Any]: ...

    @property
    def match_fields(self) -> list[str] | None: ...

    async def add(
        self,
        data: dict[str, Any],
        source_stage: str = "",
        source_node_id: str = "",
    ) -> str: ...

    async def get(self, record_id: str) -> BankRecord | None: ...

    async def update(
        self,
        record_id: str,
        data: dict[str, Any],
        modified_in_stage: str = "",
    ) -> bool: ...

    async def remove(self, record_id: str) -> bool: ...

    async def count(self) -> int: ...

    async def all(self) -> list[BankRecord]: ...

    async def clear(self) -> None: ...

    async def find(self, **field_values: Any) -> list[BankRecord]: ...

    async def to_dict(self) -> dict[str, Any]: ...

    async def close(self) -> None: ...

    async def aclose(self) -> None: ...


# =====================================================================
# Shared core logic
# =====================================================================


class _BankCore:
    """Shared logic for MemoryBank and AsyncMemoryBank.

    Holds configuration state and provides pure-logic methods
    (validation, record creation, duplicate checking, serialization
    config).  Does NOT call the database — callers handle all DB I/O.
    """

    def __init__(
        self,
        name: str,
        schema: dict[str, Any],
        *,
        max_records: int | None = None,
        duplicate_strategy: str = "allow",
        match_fields: list[str] | None = None,
        storage_mode: str = "inline",
        owner: str | None = None,
        scope: str = PRIVATE_SCOPE,
    ) -> None:
        if scope not in BANK_SCOPES:
            raise ConfigurationError(
                f"Bank {name!r}: unknown scope {scope!r}; expected one of: {', '.join(BANK_SCOPES)}",
                context={"setting": "scope"},
            )
        problem = _strategy_problem(duplicate_strategy)
        if problem:
            raise ConfigurationError(
                f"Bank {name!r}: {problem}", context={"setting": "duplicate_strategy"}
            )
        self._name = name
        self._schema = schema
        self._max_records = max_records
        self._duplicate_strategy = duplicate_strategy
        self._match_fields = match_fields
        self._storage_mode = storage_mode
        self._owner = owner
        self._scope = scope

    # -- Properties --

    @property
    def name(self) -> str:
        """Bank identifier."""
        return self._name

    @property
    def schema(self) -> dict[str, Any]:
        """Schema definition for this bank's records."""
        return self._schema

    @property
    def match_fields(self) -> list[str] | None:
        """Fields used for duplicate detection."""
        return self._match_fields

    @property
    def max_records(self) -> int | None:
        """Optional cap on the number of records."""
        return self._max_records

    @property
    def duplicate_strategy(self) -> str:
        """How to handle duplicates: ``allow``, ``reject``, or ``merge``."""
        return self._duplicate_strategy

    @property
    def storage_mode(self) -> str:
        """Serialization mode: ``inline`` or ``external``."""
        return self._storage_mode

    @property
    def owner(self) -> str | None:
        """Whose records this bank adds, ``None`` when it keeps none apart."""
        return self._owner

    @property
    def scope(self) -> str:
        """Whose records this bank reads: ``private`` or ``shared``."""
        return self._scope

    # -- Ownership (pure) --

    def reads(self, db_record: Record) -> bool:
        """Whether the bank returns this record, one it was asked for by ID."""
        if self._owner is None or self._scope == SHARED_SCOPE:
            return True
        return (db_record.metadata or {}).get("owner") == self._owner

    def owned_query(self) -> Query:
        """Asks for the records of the bank's owner: every record, without one."""
        if self._owner is None:
            return Query()
        return Query(filters=[Filter(_OWNER_FIELD, Operator.EQ, self._owner)])

    def read_query(self, field_values: Mapping[str, Any] | None = None) -> Query:
        """Asks for the records the bank returns, those with ``field_values``."""
        query = Query() if self._scope == SHARED_SCOPE else self.owned_query()
        query.filters.extend(
            Filter(name, Operator.EQ, value) for name, value in (field_values or {}).items()
        )
        return query

    def unowned_query(self) -> Query | None:
        """Asks for the records left out because nobody owns them; ``None`` if none are."""
        if self._owner is None or self._scope == SHARED_SCOPE:
            return None
        return Query(filters=[Filter(_OWNER_FIELD, Operator.NOT_EXISTS)])

    def to_restore(self, stored: BankRecord, existing: Record | None) -> Record | None:
        """The DB ``Record`` to create for one read back from a serialized bank.

        It becomes the owner's. ``existing`` is what the database already has
        under its ID. One the bank reads is this same record, restored before,
        so there is nothing to create (``None``); any other is somebody
        else's, and this one takes a new ID.
        """
        if self._owner is not None:
            if existing is not None and self.reads(existing):
                return None
            record_id = stored.record_id if existing is None else self._new_record_id()
            stored = replace(stored, record_id=record_id, owner=self._owner)
        return self.bank_record_to_db_record(stored)

    @staticmethod
    def _new_record_id() -> str:
        return uuid.uuid4().hex[:12]

    # -- Validation (pure) --

    def validate(self, data: dict[str, Any]) -> None:
        """Check required fields are present and non-None.

        Raises:
            ValueError: If any required field is missing or ``None``.
        """
        required = self._schema.get("required", [])
        missing = [f for f in required if data.get(f) is None]
        if missing:
            raise ValueError(f"Bank '{self._name}': missing required fields: {missing}")

    # -- Capacity check (pure) --

    def check_capacity(self, current_count: int) -> None:
        """Raise ``ValueError`` if adding would exceed ``max_records``.

        Args:
            current_count: Current number of records in the bank.
        """
        if self._max_records is not None and current_count >= self._max_records:
            raise ValueError(f"Bank '{self._name}' is full (max_records={self._max_records})")

    # -- Duplicate detection (pure — caller passes existing records) --

    def check_duplicate(
        self,
        data: dict[str, Any],
        existing_records: list[BankRecord],
    ) -> BankRecord | None:
        """Check if a record with matching fields already exists.

        Uses ``match_fields`` if set, otherwise compares the union of
        keys from both the new and existing records.

        Args:
            data: New record data.
            existing_records: All current ``BankRecord`` objects.

        Returns:
            The existing ``BankRecord`` if a duplicate is found,
            ``None`` otherwise.
        """
        for existing in existing_records:
            fields_to_check = self._match_fields or list(
                set(data.keys()) | set(existing.data.keys())
            )
            if all(existing.data.get(f) == data.get(f) for f in fields_to_check):
                return existing
        return None

    # -- Record creation (pure) --

    def create_bank_record(
        self,
        data: dict[str, Any],
        source_stage: str = "",
        source_node_id: str = "",
    ) -> tuple[BankRecord, Record]:
        """Create a ``BankRecord`` and its corresponding DB ``Record``.

        Generates a unique record ID and current timestamps.

        Args:
            data: Field values for the new record.
            source_stage: Wizard stage that created this record.
            source_node_id: Conversation tree node that created this record.

        Returns:
            Tuple of ``(BankRecord, Record)`` ready for DB insertion.
        """
        now = time.time()
        record_id = self._new_record_id()
        bank_record = BankRecord(
            record_id=record_id,
            data=dict(data),
            source_stage=source_stage,
            source_node_id=source_node_id,
            created_at=now,
            updated_at=now,
            owner=self._owner,
        )
        db_record = Record(
            data=bank_record.data,
            metadata={
                "record_id": record_id,
                "source_stage": source_stage,
                "source_node_id": source_node_id,
                "created_at": now,
                "updated_at": now,
                **self._owner_stamp(self._owner),
            },
            storage_id=record_id,
        )
        return bank_record, db_record

    def create_updated_record(
        self,
        data: dict[str, Any],
        existing_meta: dict[str, Any],
        modified_in_stage: str = "",
    ) -> Record:
        """Create an updated DB ``Record`` from new data and existing metadata.

        Args:
            data: New field values.
            existing_meta: Existing DB record metadata.
            modified_in_stage: Wizard stage performing the update.

        Returns:
            ``Record`` ready for DB update.
        """
        now = time.time()
        updated_meta = {**existing_meta, "updated_at": now}
        if modified_in_stage:
            updated_meta["modified_in_stage"] = modified_in_stage
        record = Record(data=dict(data), metadata=updated_meta)
        rid = existing_meta.get("record_id", "")
        if rid:
            record.storage_id = rid
        return record

    # -- DB Record ↔ BankRecord conversion (static, pure) --

    @staticmethod
    def _owner_stamp(owner: str | None) -> Mapping[str, str]:
        """The metadata that says whose a record is, empty for nobody's."""
        return {} if owner is None else {"owner": owner}

    @staticmethod
    def to_bank_record(db_record: Record) -> BankRecord:
        """Convert a dataknobs ``Record`` to a ``BankRecord``."""
        meta = db_record.metadata or {}
        return BankRecord(
            record_id=meta.get("record_id", ""),
            data=dict(db_record.data) if db_record.data else {},
            source_stage=meta.get("source_stage", ""),
            source_node_id=meta.get("source_node_id", ""),
            created_at=_unix_time(meta.get("created_at")),
            updated_at=_unix_time(meta.get("updated_at")),
            modified_in_stage=meta.get("modified_in_stage"),
            owner=meta.get("owner"),
        )

    @staticmethod
    def bank_record_to_db_record(bank_record: BankRecord) -> Record:
        """Convert a ``BankRecord`` back to a DB ``Record``.

        Used during ``from_dict()`` deserialization.
        """
        return Record(
            data=bank_record.data,
            metadata={
                "record_id": bank_record.record_id,
                "source_stage": bank_record.source_stage,
                "source_node_id": bank_record.source_node_id,
                "created_at": bank_record.created_at,
                "updated_at": bank_record.updated_at,
                "modified_in_stage": bank_record.modified_in_stage,
                **_BankCore._owner_stamp(bank_record.owner),
            },
            storage_id=bank_record.record_id,
        )

    # -- Node ancestry (pure) --

    @staticmethod
    def is_ancestor_or_equal(node_id: str, checkpoint_id: str | None) -> bool:
        """Check if ``node_id`` is an ancestor of (or equal to) ``checkpoint_id``.

        Uses dot-notation node IDs from the conversation tree.
        The root node (``""``) is an ancestor of everything.

        A ``None`` ``checkpoint_id`` denotes the empty "before any message
        exists" anchor (used when undoing back through the very first turn):
        nothing is an ancestor of the empty pre-tree state, so this returns
        ``False`` for every node — every record is post-checkpoint and is
        removed, reverting the bank to empty.
        """
        if checkpoint_id is None:
            return False
        if node_id == checkpoint_id:
            return True
        if node_id == "":
            return True
        return checkpoint_id.startswith(node_id + ".")

    @staticmethod
    def is_after_checkpoint(
        record: BankRecord, checkpoint_id: str | None, kept: Collection[str] | None
    ) -> bool:
        """Whether an undo to the checkpoint removes ``record``."""
        if record.source_node_id is None:
            return False
        if kept is not None:
            return record.record_id not in kept
        return not _BankCore.is_ancestor_or_equal(record.source_node_id, checkpoint_id)

    # -- Serialization helpers (pure) --

    def to_config_dict(self) -> dict[str, Any]:
        """Return the bank configuration as a dict (no records).

        ``owner`` and ``scope`` are left out: whoever restores the bank says
        whose it is and what it reads, not the stored form.
        """
        return {
            "name": self._name,
            "schema": self._schema,
            "max_records": self._max_records,
            "duplicate_strategy": self._duplicate_strategy,
            "match_fields": self._match_fields,
            "storage_mode": self._storage_mode,
        }

    @staticmethod
    def extract_config(d: dict[str, Any]) -> dict[str, Any]:
        """Extract constructor kwargs from a serialized dict.

        A bank could once be built with a duplicate strategy that does not
        exist, and added every duplicate. One stored then is read as what it
        did, so that its conversation can still be restored.
        """
        duplicate_strategy = d.get("duplicate_strategy", "allow")
        if duplicate_strategy not in DUPLICATE_STRATEGIES:
            logger.warning(
                "Stored bank '%s' names an unknown duplicate_strategy %r; reading it as 'allow'",
                d["name"],
                duplicate_strategy,
            )
            duplicate_strategy = "allow"
        return {
            "name": d["name"],
            "schema": d.get("schema", {}),
            "max_records": d.get("max_records"),
            "duplicate_strategy": duplicate_strategy,
            "match_fields": d.get("match_fields"),
            "storage_mode": d.get("storage_mode", "inline"),
        }


# =====================================================================
# Sync implementation
# =====================================================================


class MemoryBank:
    """Typed collection of structured records for wizard data collection.

    Backed by any ``SyncDatabase`` backend (memory, SQLite, PostgreSQL, etc.).

    Args:
        name: Bank identifier (e.g. ``"ingredients"``).
        schema: JSON-Schema-like dict.  Only ``required`` is enforced
            (fields that must be present and non-None).
        db: Sync database backend for record storage. A call to a persistent
            one blocks, so where there is an event loop give the bank a
            ``BufferedDatabase``, with ``refresh()`` and ``flush()``.
        max_records: Optional cap on the number of records.
        duplicate_strategy: How to handle duplicates:
            ``"allow"`` (default), ``"reject"``, or ``"merge"``.
        match_fields: Fields used for duplicate detection.  ``None``
            means all data fields are compared.
        storage_mode: ``"inline"`` serialises all records in ``to_dict()``;
            ``"external"`` stores only the bank reference (records live
            in the persistent backend).
        owner: Whose records this bank adds. A bank with an owner leaves
            other owners' records alone, so several can use one database:
            see ``scope``. Without one, every record is its own.
        scope: What a bank with an owner reads. ``"private"`` (default) is its
            own records; ``"shared"`` is every record in the database, any of
            which it can then update or remove by ID. Clearing the bank and
            undoing reach only its own records either way.
    """

    def __init__(
        self,
        name: str,
        schema: dict[str, Any],
        db: SyncDatabase,
        *,
        max_records: int | None = None,
        duplicate_strategy: str = "allow",
        match_fields: list[str] | None = None,
        storage_mode: str = "inline",
        owns_db: bool = False,
        owner: str | None = None,
        scope: str = PRIVATE_SCOPE,
    ) -> None:
        self._core = _BankCore(
            name=name,
            schema=schema,
            max_records=max_records,
            duplicate_strategy=duplicate_strategy,
            match_fields=match_fields,
            storage_mode=storage_mode,
            owner=owner,
            scope=scope,
        )
        self._db = db
        # A caller-supplied db is left to the caller by default — closing
        # this bank must not tear down a db shared with another holder.
        # Pass ``owns_db=True`` (or build via ``from_dict(db=None)``) when
        # the db was created for this bank's exclusive use.
        self._owns_db = owns_db
        self._on_add_hooks: list[BankHook] = []
        self._on_update_hooks: list[BankHook] = []
        self._on_remove_hooks: list[BankHook] = []
        self._hook_keys: set[str] = set()

    # -----------------------------------------------------------------
    # Properties (delegate to core)
    # -----------------------------------------------------------------

    @property
    def name(self) -> str:
        """Bank identifier."""
        return self._core.name

    @property
    def schema(self) -> dict[str, Any]:
        """Schema definition for this bank's records."""
        return self._core.schema

    @property
    def match_fields(self) -> list[str] | None:
        """Fields used for duplicate detection, or ``None`` for all-field comparison."""
        return self._core.match_fields

    @property
    def owner(self) -> str | None:
        """Whose records this bank adds, ``None`` when it keeps none apart."""
        return self._core.owner

    @property
    def scope(self) -> str:
        """Whose records this bank reads: ``"private"`` or ``"shared"``."""
        return self._core.scope

    # -----------------------------------------------------------------
    # CRUD
    # -----------------------------------------------------------------

    def add(
        self,
        data: dict[str, Any],
        source_stage: str = "",
        source_node_id: str = "",
    ) -> str:
        """Add a record to the bank.

        Args:
            data: Field values for the new record.
            source_stage: Name of the wizard stage that produced this record.
            source_node_id: Conversation tree node that created this record.
                Used for checkpoint-based undo.

        Returns:
            The new record's ID — or, when a duplicate is detected under
            ``"reject"`` or ``"merge"``, the ID of the existing record that
            matched. Neither strategy raises: ``"reject"`` returns that ID and
            leaves the matched record's data alone, ``"merge"`` updates it
            first, and both hand back the ID that now represents the data. A
            caller distinguishing "stored" from "already present" must compare
            the returned ID rather than catch an exception.

        Raises:
            ValueError: If required fields are missing or the bank is full.
        """
        self._core.validate(data)
        if self._core.max_records is not None:
            self._core.check_capacity(self.count())

        # Duplicate detection
        if self._core.duplicate_strategy != "allow":
            existing = self._core.check_duplicate(data, self.all())
            if existing is not None:
                if self._core.duplicate_strategy == "reject":
                    logger.debug(
                        "Duplicate rejected in bank '%s': matches record %s",
                        self._core.name,
                        existing.record_id,
                    )
                    return existing.record_id
                if self._core.duplicate_strategy == "merge":
                    merged = {**existing.data, **data}
                    self.update(existing.record_id, merged)
                    logger.debug(
                        "Duplicate merged in bank '%s': updated record %s",
                        self._core.name,
                        existing.record_id,
                    )
                    return existing.record_id

        bank_record, db_record = self._core.create_bank_record(data, source_stage, source_node_id)
        self._db.create(db_record)
        logger.debug(
            "Added record %s to bank '%s'",
            bank_record.record_id,
            self._core.name,
        )
        self._fire_hooks(self._on_add_hooks, bank_record)
        return bank_record.record_id

    def get(self, record_id: str) -> BankRecord | None:
        """Retrieve a record by ID.  Returns ``None`` if not found."""
        db_record = self._read(record_id)
        if db_record is None:
            return None
        return _BankCore.to_bank_record(db_record)

    def update(
        self,
        record_id: str,
        data: dict[str, Any],
        modified_in_stage: str = "",
    ) -> bool:
        """Update a record's data fields.

        Args:
            record_id: ID of the record to update.
            data: New field values.
            modified_in_stage: Wizard stage performing the update
                (for provenance tracking).

        Returns:
            ``True`` if the record was found and updated.
        """
        db_record = self._read(record_id)
        if db_record is None:
            return False
        meta = db_record.metadata or {}
        self._core.validate(data)
        updated_record = self._core.create_updated_record(data, meta, modified_in_stage)
        self._db.update(record_id, updated_record)
        logger.debug(
            "Updated record %s in bank '%s'",
            record_id,
            self._core.name,
        )
        updated_bank_record = replace(
            _BankCore.to_bank_record(updated_record),
            record_id=record_id,
            modified_in_stage=modified_in_stage or None,
        )
        self._fire_hooks(self._on_update_hooks, updated_bank_record)
        return True

    def remove(self, record_id: str) -> bool:
        """Remove a record by ID.

        Returns:
            ``True`` if the record was found and removed.
        """
        record = self.get(record_id)
        if record is None:
            return False
        result = self._db.delete(record_id)
        if result:
            logger.debug(
                "Removed record %s from bank '%s'",
                record_id,
                self._core.name,
            )
            self._fire_hooks(self._on_remove_hooks, record)
        return result

    # -----------------------------------------------------------------
    # Collection operations
    # -----------------------------------------------------------------

    def count(self) -> int:
        """Number of records in the bank."""
        query = self._core.read_query()
        return self._db.count(query if query.filters else None)

    def all(self) -> list[BankRecord]:
        """Return all records, ordered by creation time."""
        records = [_BankCore.to_bank_record(r) for r in self._db.search(self._core.read_query())]
        records.sort(key=lambda r: r.created_at)
        return records

    def count_without_owner(self) -> int:
        """Number of records left out of a private bank because nobody owns them.

        Such records were stored before the bank had an owner. They can be
        read with ``scope="shared"``.

        Raises:
            RuntimeError: The bank has a ``BufferedDatabase``, which holds
                only what the bank reads. Ask an ``AsyncMemoryBank``.
        """
        if isinstance(self._db, BufferedDatabase):
            raise RuntimeError(
                f"Bank {self._core.name!r} holds only the records it reads; "
                "ask an AsyncMemoryBank on its database for the others."
            )
        query = self._core.unowned_query()
        return 0 if query is None else self._db.count(query)

    def clear(self) -> None:
        """Remove every record of the bank's owner."""
        for db_record in self._db.search(self._core.owned_query()):
            if db_record.storage_id is not None:
                self._db.delete(db_record.storage_id)
        logger.debug("Cleared bank '%s'", self._core.name)

    def undo_to_checkpoint(
        self, checkpoint_node_id: str | None, *, kept: Collection[str] | None = None
    ) -> int:
        """Remove records added after the checkpoint node.

        Removes the records not in ``kept``. Without it, removes those whose
        ``source_node_id`` is NOT an ancestor of (or equal to) the checkpoint
        node, which is right only while the conversation has not branched: a
        record added on a branch the checkpoint is beside, not below, is
        removed although it came first. Only the bank owner's records: node
        IDs are positions in one conversation's tree, so they say nothing
        about another's.

        v1 scope: append-only undo. Records that were MODIFIED after
        the checkpoint are NOT reverted to their pre-modification state.
        Only records ADDED after the checkpoint are removed.

        A record with no tree provenance (``source_node_id is None``) is
        never removed — it is not anchored to any turn, so node-based undo
        leaves it alone. A record at the root node (``source_node_id == ""``,
        e.g. a turn-0 record on a no-system-prompt tree) IS a real anchored
        record: it is an ancestor of every real checkpoint (kept on a
        later-turn undo) but is removed on a total revert (``None``).

        Args:
            checkpoint_node_id: Node ID to revert to, or ``None`` for the
                empty "before any message" anchor (undoing back through the
                first turn), which removes every anchored record (including
                root-node records) — reverting the bank to empty.
            kept: IDs of the records the bank had at the checkpoint, when the
                caller knows them.

        Returns:
            Number of records removed.
        """
        removed = 0
        for db_record in self._db.search(self._core.owned_query()):
            record = _BankCore.to_bank_record(db_record)
            if _BankCore.is_after_checkpoint(record, checkpoint_node_id, kept):
                self._db.delete(record.record_id)
                removed += 1
        if removed:
            logger.debug(
                "Undo checkpoint in bank '%s': removed %d records (checkpoint=%s)",
                self._core.name,
                removed,
                checkpoint_node_id,
            )
        return removed

    # -----------------------------------------------------------------
    # Search / filter
    # -----------------------------------------------------------------

    def find(self, **field_values: Any) -> list[BankRecord]:
        """Find records matching exact field values.

        Args:
            **field_values: Field name/value pairs to match.

        Returns:
            List of matching ``BankRecord`` objects.
        """
        results = self._db.search(self._core.read_query(field_values))
        records = [_BankCore.to_bank_record(r) for r in results]
        records.sort(key=lambda r: r.created_at)
        return records

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    def _read(self, record_id: str) -> Record | None:
        """The raw ``Record`` with this ID, if this bank reads it."""
        db_record = self._db.read(record_id)
        return db_record if db_record is not None and self._core.reads(db_record) else None

    # -----------------------------------------------------------------
    # A database held in memory
    # -----------------------------------------------------------------

    async def refresh(self) -> None:
        """Read the bank's records again from the database behind a ``BufferedDatabase``.

        Changes not yet flushed are flushed first. Does nothing for a bank on
        any other database, which has no second copy to bring up to date.
        """
        if isinstance(self._db, BufferedDatabase):
            await self._db.load(self._core.read_query())

    async def flush(self) -> None:
        """Store what has been changed, in the database behind a ``BufferedDatabase``.

        A change the database refuses is undone here, and its error raised.
        Does nothing for a bank on any other database, which has stored it.
        """
        if isinstance(self._db, BufferedDatabase):
            await self._db.flush()

    def discard_changes(self) -> None:
        """Undo what has been changed and not yet flushed."""
        if isinstance(self._db, BufferedDatabase):
            self._db.discard()

    async def restore(self, records: Collection[dict[str, Any]]) -> None:
        """Add serialized records to the bank, as ``from_dict()`` does.

        For a bank on a ``BufferedDatabase``, which has to look them up first.
        """
        if isinstance(self._db, BufferedDatabase):
            await self._db.fetch([record["record_id"] for record in records])
        self._restore(records)

    def _restore(self, records: Iterable[dict[str, Any]]) -> None:
        for rec_dict in records:
            stored = BankRecord.from_dict(rec_dict)
            existing = None if self._core.owner is None else self._db.read(stored.record_id)
            record = self._core.to_restore(stored, existing)
            if record is not None:
                self._db.create(record)

    # -----------------------------------------------------------------
    # Lifecycle hooks (AD-4)
    # -----------------------------------------------------------------

    def on_add(self, hook: BankHook, *, key: str | None = None) -> None:
        """Register a hook called after a record is added.

        Args:
            hook: Callback receiving the new ``BankRecord``.
            key: Optional idempotent key — if already registered, skip.
                Keys are scoped per event type (add/update/remove).
        """
        scoped = f"add:{key}" if key is not None else None
        if scoped is not None and scoped in self._hook_keys:
            return
        self._on_add_hooks.append(hook)
        if scoped is not None:
            self._hook_keys.add(scoped)

    def on_update(self, hook: BankHook, *, key: str | None = None) -> None:
        """Register a hook called after a record is updated.

        Args:
            hook: Callback receiving the updated ``BankRecord``.
            key: Optional idempotent key — if already registered, skip.
                Keys are scoped per event type (add/update/remove).
        """
        scoped = f"update:{key}" if key is not None else None
        if scoped is not None and scoped in self._hook_keys:
            return
        self._on_update_hooks.append(hook)
        if scoped is not None:
            self._hook_keys.add(scoped)

    def on_remove(self, hook: BankHook, *, key: str | None = None) -> None:
        """Register a hook called after a record is removed.

        Args:
            hook: Callback receiving the removed ``BankRecord``.
            key: Optional idempotent key — if already registered, skip.
                Keys are scoped per event type (add/update/remove).
        """
        scoped = f"remove:{key}" if key is not None else None
        if scoped is not None and scoped in self._hook_keys:
            return
        self._on_remove_hooks.append(hook)
        if scoped is not None:
            self._hook_keys.add(scoped)

    def _fire_hooks(self, hooks: list[BankHook], record: BankRecord) -> None:
        """Invoke all hooks, logging and continuing on failure."""
        for hook in hooks:
            try:
                hook(record)
            except Exception:
                logger.warning(
                    "Lifecycle hook failed for record %s in bank '%s'",
                    record.record_id,
                    self._core.name,
                    exc_info=True,
                )

    # -----------------------------------------------------------------
    # Serialization
    # -----------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying database connection if this bank owns it.

        A db supplied by the caller (``owns_db=False``, the default for
        direct construction) is left open so a db shared across banks
        survives one bank's close. A db this bank built for its own use
        (``from_dict(db=None)``, or an explicit ``owns_db=True``) is torn
        down here.
        """
        if isinstance(self._db, BufferedDatabase) and self._db.has_changes:
            logger.warning(
                "Memory bank '%s' is closed with changes that were never flushed; they are lost",
                self._core.name,
            )
        close_if_owned_sync(self._db, self._owns_db)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the bank to a plain dict.

        In ``inline`` mode, all records are included.
        In ``external`` mode, only the bank reference is stored.
        """
        base = self._core.to_config_dict()
        if self._core.storage_mode == "inline":
            base["records"] = [r.to_dict() for r in self.all()]
        return base

    @classmethod
    def from_dict(
        cls,
        d: dict[str, Any],
        db: SyncDatabase | None = None,
        *,
        owns_db: bool | None = None,
        storage_mode: str | None = None,
        owner: str | None = None,
        scope: str = PRIVATE_SCOPE,
    ) -> MemoryBank:
        """Deserialize a bank from a plain dict.

        Args:
            d: Serialized bank dict (from ``to_dict()``).
            db: Optional pre-configured database backend.  When ``None``
                a fresh ``SyncMemoryDatabase`` is created and any
                serialized records are re-inserted (inline mode).
            owns_db: Whether the bank owns the db's lifecycle (closes it on
                ``close()``).  When ``None`` (default) ownership is inferred
                — a bank that builds its own db (``db is None``) owns it,
                while a caller-supplied db is left to the caller.  Pass
                ``True`` explicitly when a db built for this bank's
                exclusive use is supplied directly (e.g. a per-bank backend
                created by a wizard factory).  An internally-built db
                (``db is None``) is always owned: an explicit
                ``owns_db=False`` is ignored in that case, since the caller
                holds no reference to close it (passing both would otherwise
                leak the db).
            storage_mode: How the bank stores its records from now on, when
                that is not what ``d`` says: a bank restored into another
                kind of database. Records in ``d`` are put in ``db`` either
                way.
            owner: As for the constructor. Records in ``d`` become the
                owner's, and one already in ``db`` is not added again.
            scope: As for the constructor.
        """
        if db is None:
            from dataknobs_data.backends.memory import SyncMemoryDatabase

            if owns_db is False:
                # Contradictory: the bank builds the db itself, so the caller
                # holds no reference to close it. Surface it rather than
                # silently leaking, then force ownership.
                warnings.warn(
                    "owns_db=False is ignored when db is None; the "
                    "internally-built db is always owned (the caller holds "
                    "no reference to close it).",
                    UserWarning,
                    stacklevel=2,
                )
            # The bank built this db itself; nobody else can close it, so it
            # must own it regardless of an explicit owns_db=False.
            db = SyncMemoryDatabase()
            owns_db = True
        elif owns_db is None:
            # Caller-supplied db defaults to caller-owned.
            owns_db = False
        config = _BankCore.extract_config(d)
        if storage_mode is not None:
            config["storage_mode"] = storage_mode
        bank = cls(db=db, owns_db=owns_db, owner=owner, scope=scope, **config)
        bank._restore(d.get("records", []))
        return bank


async def flush_banks(banks: Iterable[SyncBankProtocol]) -> None:
    """Flush each ``MemoryBank`` among these; another kind stores as it is called.

    If one cannot be, what the rest have not flushed is undone too, so that
    none of it is stored later, after its caller was told it had failed.
    """
    remaining = [bank for bank in banks if isinstance(bank, MemoryBank)]
    try:
        while remaining:
            await remaining[0].flush()
            remaining.pop(0)
    except BaseException:
        for bank in remaining:
            bank.discard_changes()
        raise


async def refresh_if_shared(bank: SyncBankProtocol) -> None:
    """Read a ``scope: shared`` bank again, before checking something against it.

    Others add to it at any time, so what was read as the turn opened may no
    longer say whether a record is a duplicate or whether there is room for it.
    """
    if isinstance(bank, MemoryBank) and bank.scope == SHARED_SCOPE:
        await bank.refresh()


def open_bank(
    name: str,
    config: dict[str, Any],
    db_factory: BankDatabaseFactory | None = None,
    *,
    stored: dict[str, Any] | None = None,
    owner: str | None = None,
) -> MemoryBank:
    """Open one configured bank, new or as it was stored.

    The config decides where the bank's records are and who reads them
    (``scope``); ``stored`` may have been written under an earlier version of
    it. A bank whose records live in ``stored`` is its holder's alone, so
    ``owner`` is used only for one with a persistent backend.

    Args:
        name: Bank identifier.
        config: The bank's configuration.
        db_factory: Opens the bank's database, which the bank then owns.
            Without one the bank is kept in memory.
        stored: The bank's serialized form (``MemoryBank.to_dict()``).
        owner: Whose records the bank adds.
    """
    if db_factory is not None:
        db, storage_mode = db_factory(name, config)
    else:
        from dataknobs_data.backends.memory import SyncMemoryDatabase

        db, storage_mode = SyncMemoryDatabase(), "inline"
    owner = None if storage_mode == "inline" else owner
    scope = config.get("scope", PRIVATE_SCOPE)
    try:
        if stored is not None:
            return MemoryBank.from_dict(
                stored, db, owns_db=True, storage_mode=storage_mode, owner=owner, scope=scope
            )
        problem = duplicate_settings_problem(config)
        if problem:
            raise ConfigurationError(
                f"Bank {name!r}: {problem}", context={"setting": "duplicate_strategy"}
            )
        duplicates = config.get("duplicate_detection") or {}
        return MemoryBank(
            name=name,
            schema=config.get("schema", {}),
            db=db,
            max_records=config.get("max_records"),
            duplicate_strategy=configured_duplicate_strategy(config),
            match_fields=config.get("match_fields") or duplicates.get("match_fields"),
            storage_mode=storage_mode,
            owns_db=True,
            owner=owner,
            scope=scope,
        )
    except BaseException:
        # No bank came of it to close the database
        db.close()
        raise


def adding_for(bank: MemoryBank, owner: str) -> MemoryBank:
    """*bank* over the same database, adding records that are *owner*'s.

    The database stays *bank*'s to close.
    """
    other = copy(bank)
    other._core = copy(bank._core)
    other._core._owner = owner
    other._owns_db = False
    return other


class EmptyBankProxy:
    """Null-object returned by ``bank('nonexistent')``.

    Prevents crashes in conditions and templates when a bank name is
    referenced but not configured.  Every method returns a safe default.
    """

    def __init__(self, name: str = "") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def schema(self) -> dict[str, Any]:
        return {}

    @property
    def match_fields(self) -> list[str] | None:
        return None

    def add(
        self,
        data: dict[str, Any],
        source_stage: str = "",
        source_node_id: str = "",
    ) -> str:
        logger.warning("add() called on EmptyBankProxy '%s'", self._name)
        return ""

    def get(self, record_id: str) -> None:
        return None

    def update(
        self,
        record_id: str,
        data: dict[str, Any],
        modified_in_stage: str = "",
    ) -> bool:
        return False

    def remove(self, record_id: str) -> bool:
        return False

    def count(self) -> int:
        return 0

    def all(self) -> list[BankRecord]:
        return []

    def clear(self) -> None:
        pass

    def find(self, **field_values: Any) -> list[BankRecord]:
        return []

    async def refresh(self) -> None:
        pass

    async def flush(self) -> None:
        pass

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self._name,
            "schema": {},
            "max_records": None,
            "duplicate_strategy": "allow",
            "match_fields": None,
            "storage_mode": "inline",
            "records": [],
        }

    def close(self) -> None:
        pass


# =====================================================================
# Async implementation
# =====================================================================


class AsyncMemoryBank:
    """Async MemoryBank backed by any ``AsyncDatabase`` backend.

    Provides the same interface as ``MemoryBank`` but with async methods
    for use with external storage backends (SQLite, PostgreSQL, etc.).

    Args:
        name: Bank identifier.
        schema: JSON-Schema-like dict (``required`` enforced).
        db: Async database backend for record storage.
        max_records: Optional cap on the number of records.
        duplicate_strategy: ``"allow"`` | ``"reject"`` | ``"merge"``.
        match_fields: Fields used for duplicate detection.
        storage_mode: ``"inline"`` serialises all records;
            ``"external"`` stores only a bank reference.
        owner: Whose records this bank adds. A bank with an owner leaves
            other owners' records alone, so several can use one database:
            see ``scope``. Without one, every record is its own.
        scope: What a bank with an owner reads. ``"private"`` (default) is its
            own records; ``"shared"`` is every record in the database, any of
            which it can then update or remove by ID. Clearing the bank and
            undoing reach only its own records either way.
    """

    def __init__(
        self,
        name: str,
        schema: dict[str, Any],
        db: AsyncDatabase,
        *,
        max_records: int | None = None,
        duplicate_strategy: str = "allow",
        match_fields: list[str] | None = None,
        storage_mode: str = "inline",
        owns_db: bool = False,
        owner: str | None = None,
        scope: str = PRIVATE_SCOPE,
    ) -> None:
        self._core = _BankCore(
            name=name,
            schema=schema,
            max_records=max_records,
            duplicate_strategy=duplicate_strategy,
            match_fields=match_fields,
            storage_mode=storage_mode,
            owner=owner,
            scope=scope,
        )
        self._db = db
        # A caller-supplied db is left to the caller by default — closing
        # this bank must not tear down a db shared with another holder.
        # Pass ``owns_db=True`` (or build via ``from_dict(db=None)``) when
        # the db was created for this bank's exclusive use.
        self._owns_db = owns_db
        self._on_add_hooks: list[AsyncBankHook] = []
        self._on_update_hooks: list[AsyncBankHook] = []
        self._on_remove_hooks: list[AsyncBankHook] = []
        self._hook_keys: set[str] = set()

    # -----------------------------------------------------------------
    # Properties (delegate to core)
    # -----------------------------------------------------------------

    @property
    def name(self) -> str:
        return self._core.name

    @property
    def schema(self) -> dict[str, Any]:
        return self._core.schema

    @property
    def match_fields(self) -> list[str] | None:
        """Fields used for duplicate detection, or ``None`` for all-field comparison."""
        return self._core.match_fields

    @property
    def owner(self) -> str | None:
        """Whose records this bank adds, ``None`` when it keeps none apart."""
        return self._core.owner

    @property
    def scope(self) -> str:
        """Whose records this bank reads: ``"private"`` or ``"shared"``."""
        return self._core.scope

    # -----------------------------------------------------------------
    # CRUD
    # -----------------------------------------------------------------

    async def add(
        self,
        data: dict[str, Any],
        source_stage: str = "",
        source_node_id: str = "",
    ) -> str:
        """Add a record to the bank.

        Args:
            data: Field values for the new record.
            source_stage: Wizard stage that produced this record.
            source_node_id: Conversation tree node that created this record.
                Used for checkpoint-based undo.
        """
        self._core.validate(data)
        if self._core.max_records is not None:
            self._core.check_capacity(await self.count())

        # Duplicate detection
        if self._core.duplicate_strategy != "allow":
            existing = self._core.check_duplicate(data, await self.all())
            if existing is not None:
                if self._core.duplicate_strategy == "reject":
                    return existing.record_id
                if self._core.duplicate_strategy == "merge":
                    merged = {**existing.data, **data}
                    await self.update(existing.record_id, merged)
                    return existing.record_id

        bank_record, db_record = self._core.create_bank_record(data, source_stage, source_node_id)
        await self._db.create(db_record)
        logger.debug(
            "Added record %s to async bank '%s'",
            bank_record.record_id,
            self._core.name,
        )
        await self._fire_hooks(self._on_add_hooks, bank_record)
        return bank_record.record_id

    async def get(self, record_id: str) -> BankRecord | None:
        """Retrieve a record by ID."""
        db_record = await self._read(record_id)
        if db_record is None:
            return None
        return _BankCore.to_bank_record(db_record)

    async def update(
        self,
        record_id: str,
        data: dict[str, Any],
        modified_in_stage: str = "",
    ) -> bool:
        """Update a record's data fields.

        Args:
            record_id: ID of the record to update.
            data: New field values.
            modified_in_stage: Wizard stage performing the update
                (for provenance tracking).
        """
        db_record = await self._read(record_id)
        if db_record is None:
            return False
        meta = db_record.metadata or {}
        self._core.validate(data)
        updated_record = self._core.create_updated_record(data, meta, modified_in_stage)
        await self._db.update(record_id, updated_record)
        updated_bank_record = replace(
            _BankCore.to_bank_record(updated_record),
            record_id=record_id,
            modified_in_stage=modified_in_stage or None,
        )
        await self._fire_hooks(self._on_update_hooks, updated_bank_record)
        return True

    async def remove(self, record_id: str) -> bool:
        """Remove a record by ID."""
        record = await self.get(record_id)
        if record is None:
            return False
        result = await self._db.delete(record_id)
        if result:
            await self._fire_hooks(self._on_remove_hooks, record)
        return result

    # -----------------------------------------------------------------
    # Collection operations
    # -----------------------------------------------------------------

    async def count(self) -> int:
        query = self._core.read_query()
        return await self._db.count(query if query.filters else None)

    async def all(self) -> list[BankRecord]:
        records = [
            _BankCore.to_bank_record(r) for r in await self._db.search(self._core.read_query())
        ]
        records.sort(key=lambda r: r.created_at)
        return records

    async def count_without_owner(self) -> int:
        """Number of records left out of a private bank because nobody owns them.

        See ``MemoryBank.count_without_owner()``.
        """
        query = self._core.unowned_query()
        return 0 if query is None else await self._db.count(query)

    async def clear(self) -> None:
        """Remove every record of the bank's owner."""
        for db_record in await self._db.search(self._core.owned_query()):
            if db_record.storage_id is not None:
                await self._db.delete(db_record.storage_id)

    async def undo_to_checkpoint(
        self, checkpoint_node_id: str | None, *, kept: Collection[str] | None = None
    ) -> int:
        """Remove records added after the checkpoint node.

        Async version of ``MemoryBank.undo_to_checkpoint()``.
        See that method for full documentation.
        """
        removed = 0
        for db_record in await self._db.search(self._core.owned_query()):
            record = _BankCore.to_bank_record(db_record)
            if _BankCore.is_after_checkpoint(record, checkpoint_node_id, kept):
                await self._db.delete(record.record_id)
                removed += 1
        if removed:
            logger.debug(
                "Undo checkpoint in async bank '%s': removed %d records (checkpoint=%s)",
                self._core.name,
                removed,
                checkpoint_node_id,
            )
        return removed

    async def find(self, **field_values: Any) -> list[BankRecord]:
        results = await self._db.search(self._core.read_query(field_values))
        records = [_BankCore.to_bank_record(r) for r in results]
        records.sort(key=lambda r: r.created_at)
        return records

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    async def _read(self, record_id: str) -> Record | None:
        """The raw ``Record`` with this ID, if this bank reads it."""
        db_record = await self._db.read(record_id)
        return db_record if db_record is not None and self._core.reads(db_record) else None

    # -----------------------------------------------------------------
    # Lifecycle hooks (AD-4)
    # -----------------------------------------------------------------

    def on_add(self, hook: AsyncBankHook, *, key: str | None = None) -> None:
        """Register a hook called after a record is added.

        Args:
            hook: Async callback receiving the new ``BankRecord``.
            key: Optional idempotent key — if already registered, skip.
                Keys are scoped per event type (add/update/remove).
        """
        scoped = f"add:{key}" if key is not None else None
        if scoped is not None and scoped in self._hook_keys:
            return
        self._on_add_hooks.append(hook)
        if scoped is not None:
            self._hook_keys.add(scoped)

    def on_update(self, hook: AsyncBankHook, *, key: str | None = None) -> None:
        """Register a hook called after a record is updated.

        Args:
            hook: Async callback receiving the updated ``BankRecord``.
            key: Optional idempotent key — if already registered, skip.
                Keys are scoped per event type (add/update/remove).
        """
        scoped = f"update:{key}" if key is not None else None
        if scoped is not None and scoped in self._hook_keys:
            return
        self._on_update_hooks.append(hook)
        if scoped is not None:
            self._hook_keys.add(scoped)

    def on_remove(self, hook: AsyncBankHook, *, key: str | None = None) -> None:
        """Register a hook called after a record is removed.

        Args:
            hook: Async callback receiving the removed ``BankRecord``.
            key: Optional idempotent key — if already registered, skip.
                Keys are scoped per event type (add/update/remove).
        """
        scoped = f"remove:{key}" if key is not None else None
        if scoped is not None and scoped in self._hook_keys:
            return
        self._on_remove_hooks.append(hook)
        if scoped is not None:
            self._hook_keys.add(scoped)

    async def _fire_hooks(self, hooks: list[AsyncBankHook], record: BankRecord) -> None:
        """Invoke all hooks, logging and continuing on failure."""
        for hook in hooks:
            try:
                await hook(record)
            except Exception:
                logger.warning(
                    "Lifecycle hook failed for record %s in bank '%s'",
                    record.record_id,
                    self._core.name,
                    exc_info=True,
                )

    # -----------------------------------------------------------------
    # Serialization
    # -----------------------------------------------------------------

    async def close(self) -> None:
        """Close the underlying database connection if this bank owns it.

        A db supplied by the caller (``owns_db=False``, the default for
        direct construction) is left open so a db shared across banks
        survives one bank's close. A db this bank built for its own use
        (``from_dict(db=None)``, or an explicit ``owns_db=True``) is torn
        down here.
        """
        await close_if_owned(self._db, self._owns_db)

    async def aclose(self) -> None:
        """Alias for :meth:`close` (stdlib ``contextlib.aclose`` convention)."""
        await self.close()

    async def to_dict(self) -> dict[str, Any]:
        """Serialize the bank to a plain dict.

        In ``inline`` mode, all records are included.
        In ``external`` mode, only the bank reference is stored.
        """
        base = self._core.to_config_dict()
        if self._core.storage_mode == "inline":
            base["records"] = [r.to_dict() for r in await self.all()]
        return base

    @classmethod
    async def from_dict(
        cls,
        d: dict[str, Any],
        db: AsyncDatabase | None = None,
        *,
        owns_db: bool | None = None,
        storage_mode: str | None = None,
        owner: str | None = None,
        scope: str = PRIVATE_SCOPE,
    ) -> AsyncMemoryBank:
        """Deserialize a bank from a plain dict.

        Args:
            d: Serialized bank dict (from ``to_dict()``).
            db: Optional pre-configured async database backend.  When
                ``None`` a fresh ``AsyncMemoryDatabase`` is created and any
                serialized records are re-inserted (inline mode).
            owns_db: Whether the bank owns the db's lifecycle (closes it on
                ``close()``).  When ``None`` (default) ownership is inferred
                — a bank that builds its own db (``db is None``) owns it,
                while a caller-supplied db is left to the caller.  Pass
                ``True`` explicitly when a db built for this bank's
                exclusive use is supplied directly (e.g. a per-bank backend
                created by a wizard factory).  An internally-built db
                (``db is None``) is always owned: an explicit
                ``owns_db=False`` is ignored in that case, since the caller
                holds no reference to close it (passing both would otherwise
                leak the db).
            storage_mode: How the bank stores its records from now on, when
                that is not what ``d`` says: a bank restored into another
                kind of database. Records in ``d`` are put in ``db`` either
                way.
            owner: As for the constructor. Records in ``d`` become the
                owner's, and one already in ``db`` is not added again.
            scope: As for the constructor.
        """
        if db is None:
            from dataknobs_data.backends.memory import AsyncMemoryDatabase

            if owns_db is False:
                # Contradictory: the bank builds the db itself, so the caller
                # holds no reference to close it. Surface it rather than
                # silently leaking, then force ownership.
                warnings.warn(
                    "owns_db=False is ignored when db is None; the "
                    "internally-built db is always owned (the caller holds "
                    "no reference to close it).",
                    UserWarning,
                    stacklevel=2,
                )
            # The bank built this db itself; nobody else can close it, so it
            # must own it regardless of an explicit owns_db=False.
            db = AsyncMemoryDatabase()
            owns_db = True
        elif owns_db is None:
            # Caller-supplied db defaults to caller-owned.
            owns_db = False
        config = _BankCore.extract_config(d)
        if storage_mode is not None:
            config["storage_mode"] = storage_mode
        bank = cls(db=db, owns_db=owns_db, owner=owner, scope=scope, **config)
        for rec_dict in d.get("records", []):
            stored = BankRecord.from_dict(rec_dict)
            existing = None if owner is None else await db.read(stored.record_id)
            record = bank._core.to_restore(stored, existing)
            if record is not None:
                await db.create(record)
        return bank
