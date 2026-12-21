# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""ArtifactBankCatalog — data-store-backed collection of artifacts.

Manages multiple compiled artifacts (e.g. recipes) in an ``AsyncDatabase``,
keyed by artifact name.  Tools interact with the catalog via list/get/save
operations; file import/export is a separate concern handled by
``artifact_io``.

Example::

    >>> from dataknobs_data.backends.memory import AsyncMemoryDatabase
    >>> from dataknobs_bots.memory.catalog import ArtifactBankCatalog
    >>> catalog = ArtifactBankCatalog(AsyncMemoryDatabase())
    >>> await catalog.save(artifact)  # doctest: +SKIP
    >>> await catalog.list()  # doctest: +SKIP
    [{'name': 'recipe', 'artifact_type': 'recipe', 'fields': {...}, 'sections': {...}}]
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Mapping
from typing import Any

from dataknobs_common.lifecycle import close_if_owned
from dataknobs_data import AsyncDatabase, Record

from .artifact_bank import ArtifactBank

logger = logging.getLogger(__name__)


class ArtifactBankCatalog:
    """Collection of compiled artifacts backed by an ``AsyncDatabase``.

    Each artifact is stored as a ``Record`` keyed by either a
    configurable field value (``entry_name_field``) or the artifact's
    type name.  The record data contains the compiled dict and an
    optional ``"previous"`` field for single-level undo.

    Args:
        db: Async database backend for storage, connected.
        artifact_config: Optional artifact configuration dict passed to
            ``ArtifactBank.from_config`` when loading entries back into
            an ``ArtifactBank``.
        entry_name_field: Optional artifact field name whose value is
            used as the catalog entry key.  When set, each distinct
            field value gets its own entry (e.g. each recipe name).
            Falls back to ``artifact.name`` if unset or the field is
            empty.
    """

    def __init__(
        self,
        db: AsyncDatabase,
        artifact_config: dict[str, Any] | None = None,
        entry_name_field: str | None = None,
        *,
        owns_db: bool = False,
    ) -> None:
        self._db = db
        self._artifact_config = artifact_config
        self._entry_name_field = entry_name_field
        # A db supplied by the caller (``owns_db=False``, the default for
        # direct construction) is left open by ``close()`` so a db shared
        # with other holders survives. A db this catalog built for itself
        # (``from_config``, which also ``connect()``s it) is torn down.
        self._owns_db = owns_db

    # -----------------------------------------------------------------
    # Entry name resolution
    # -----------------------------------------------------------------

    def resolve_entry_name(self, artifact: ArtifactBank) -> str:
        """Resolve the catalog entry key for this artifact.

        If ``entry_name_field`` is configured and the artifact has a
        non-empty value for that field, the field value is used as the
        key.  Otherwise falls back to ``artifact.name``.

        Args:
            artifact: The artifact to resolve a key for.

        Returns:
            The catalog entry key string.
        """
        if self._entry_name_field:
            value = artifact.field(self._entry_name_field)
            if value:
                return str(value)
        return artifact.name

    # -----------------------------------------------------------------
    # Read operations
    # -----------------------------------------------------------------

    async def list(self) -> list[dict[str, Any]]:
        """List summary info for all catalog entries.

        Returns:
            List of dicts with:

            - ``name``: The catalog entry key (``storage_id``), usable
              with ``get()``, ``load_into()``, ``delete()``, and
              ``revert()``.
            - ``artifact_type``: The artifact type name (e.g.
              ``"recipe"``).
            - ``fields``: Dict of scalar field names to their values.
            - ``sections``: Dict of section names to record counts.
        """
        records = await self._db.all()
        entries: list[dict[str, Any]] = []
        for record in records:
            data = record.data
            compiled = data.get("compiled", {})
            name = record.storage_id or ""
            artifact_type = compiled.get("_artifact_name", "unknown")
            fields: dict[str, Any] = {}
            sections: dict[str, int] = {}
            for key, value in compiled.items():
                if key.startswith("_"):
                    continue
                if isinstance(value, list) and all(isinstance(v, dict) for v in value):
                    sections[key] = len(value)
                else:
                    fields[key] = value
            entries.append(
                {
                    "name": name,
                    "artifact_type": artifact_type,
                    "fields": fields,
                    "sections": sections,
                }
            )
        return entries

    async def get(self, name: str) -> dict[str, Any] | None:
        """Get a compiled artifact dict by name.

        Args:
            name: Artifact name (the ``_artifact_name`` value).

        Returns:
            The compiled dict, or ``None`` if not found.
        """
        record = await self._db.read(name)
        if record is None:
            return None
        return record.data.get("compiled")

    async def count(self) -> int:
        """Return the number of entries in the catalog."""
        return await self._db.count()

    # -----------------------------------------------------------------
    # Write operations
    # -----------------------------------------------------------------

    async def save(self, artifact: ArtifactBank) -> str:
        """Validate, compile, and upsert an artifact into the catalog.

        The artifact is stored under a key resolved by
        ``resolve_entry_name()`` (either the configured field value or
        the artifact type name).

        Before overwriting, the existing compiled data is preserved as a
        ``"previous"`` field in the new record, enabling single-level
        undo via ``revert()``.

        Args:
            artifact: The artifact to save.

        Returns:
            The catalog entry key under which the artifact was stored.

        Raises:
            ValueError: If the artifact fails validation.
        """
        errors = artifact.validate()
        if errors:
            raise ValueError(f"Cannot save artifact '{artifact.name}': " + "; ".join(errors))
        key = self.resolve_entry_name(artifact)
        compiled = artifact.compile()

        # Preserve previous version for single-level undo.
        existing = await self._db.read(key)
        previous = existing.data.get("compiled") if existing else None

        record = Record(
            {"compiled": compiled, "previous": previous},
            storage_id=key,
        )
        await self._db.upsert(key, record)
        logger.info(
            "Saved artifact '%s' to catalog as '%s' (%d sections)",
            artifact.name,
            key,
            len(artifact.sections),
        )
        return key

    async def auto_save(self, artifact: ArtifactBank) -> str | None:
        """Store the artifact's sections, then save it if it is valid.

        For saving as a side effect of something else: an artifact that
        does not validate is skipped, and a save that fails is logged, not
        raised. The sections are stored first, so the catalog never holds
        a record its section's database refused; that refusal is raised.

        Args:
            artifact: The artifact to save.

        Returns:
            The catalog entry key, or ``None`` if nothing was saved.
        """
        await artifact.flush()
        errors = artifact.validate()
        if errors:
            logger.debug("Auto-save of artifact '%s' skipped: %s", artifact.name, errors)
            return None
        try:
            return await self.save(artifact)
        except Exception:
            logger.warning("Auto-save of artifact '%s' failed", artifact.name, exc_info=True)
            return None

    async def delete(self, name: str) -> bool:
        """Remove an entry by name.

        Args:
            name: Artifact name to remove.

        Returns:
            ``True`` if the entry was found and deleted.
        """
        if not await self._db.exists(name):
            return False
        await self._db.delete(name)
        logger.info("Deleted artifact '%s' from catalog", name)
        return True

    async def revert(self, name: str) -> bool:
        """Restore the previous version of a catalog entry.

        Reads the ``"previous"`` field from the DB record and overwrites
        ``"compiled"`` with it.  Sets ``"previous"`` to ``None`` — there
        is no cascading undo.

        Args:
            name: Catalog entry name to revert.

        Returns:
            ``True`` if the entry was reverted, ``False`` if no entry or
            no previous version exists.
        """
        record = await self._db.read(name)
        if record is None:
            return False
        previous = record.data.get("previous")
        if previous is None:
            return False
        reverted = Record(
            {"compiled": previous, "previous": None},
            storage_id=name,
        )
        await self._db.upsert(name, reverted)
        logger.info("Reverted catalog entry '%s' to previous version", name)
        return True

    # -----------------------------------------------------------------
    # Load into an existing ArtifactBank
    # -----------------------------------------------------------------

    async def load_into(self, name: str, target: ArtifactBank) -> bool:
        """Load a catalog entry into an existing ``ArtifactBank``.

        Replaces the target's fields and section records with the
        catalog entry via ``replace_from_compiled``. The sections are
        changed in memory: ``await target.flush()`` stores them.

        Args:
            name: Artifact name to load.
            target: The ``ArtifactBank`` to populate.

        Returns:
            ``True`` if the entry was found and loaded.
        """
        compiled = await self.get(name)
        if compiled is None:
            return False
        target.replace_from_compiled(compiled, source_stage="catalog")
        logger.info(
            "Loaded artifact '%s' from catalog into target",
            name,
        )
        return True

    # -----------------------------------------------------------------
    # Factory
    # -----------------------------------------------------------------

    @staticmethod
    def backend_settings(config: Mapping[str, Any]) -> dict[str, Any]:
        """The settings the database factory is given for a catalog config.

        ``backend_config``, with ``backend`` added when the config names one.

        Args:
            config: Catalog configuration dict.

        Returns:
            A new dict, safe to change.
        """
        settings = dict(config.get("backend_config", {}))
        # Forwarded only when this config actually names one. Supplying a
        # default here consumed the distinction between "no backend was
        # chosen" and "memory was chosen" before the factory -- the only
        # place positioned to report it -- ever saw the config. It also
        # overwrote a backend named inside ``backend_config``, since the
        # outer default was written unconditionally.
        if "backend" in config:
            settings["backend"] = config["backend"]
        return settings

    @classmethod
    def create_database(cls, config: Mapping[str, Any]) -> AsyncDatabase:
        """The database a catalog configured so keeps its entries in, not connected.

        Synchronous, since the factory may read a file to build it: call it
        off the event loop.

        Args:
            config: Catalog configuration dict.
        """
        from dataknobs_data import async_database_factory

        db: AsyncDatabase = async_database_factory.create(**cls.backend_settings(config))
        return db

    @classmethod
    async def from_config(cls, config: dict[str, Any]) -> ArtifactBankCatalog:
        """Create a catalog from a configuration dict, with a database of its own.

        Config keys:
            backend: Database backend type (default ``"memory"``).
            backend_config: Dict passed to the database factory.
            artifact_config: Optional artifact configuration for loads.
            entry_name_field: Optional artifact field naming each entry.

        Args:
            config: Configuration dict.

        Returns:
            Configured ``ArtifactBankCatalog`` instance, which closes its
            database when it is closed.
        """
        db = await asyncio.to_thread(cls.create_database, config)
        try:
            await db.connect()
        except BaseException:
            with contextlib.suppress(Exception):
                await db.close()
            raise
        return cls(
            db=db,
            artifact_config=config.get("artifact_config"),
            entry_name_field=config.get("entry_name_field"),
            # The factory built and connected this db, so the catalog owns it.
            owns_db=True,
        )

    # -----------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------

    async def close(self) -> None:
        """Close the backing db if this catalog owns it.

        A db built by ``from_config`` (which also ``connect()``s it) is
        owned and torn down here; a db injected via the constructor is
        left open for its owner.
        """
        await close_if_owned(self._db, self._owns_db)
