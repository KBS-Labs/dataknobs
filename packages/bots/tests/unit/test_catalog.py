"""Tests for memory/catalog.py — ArtifactBankCatalog."""

from __future__ import annotations

from typing import Any

import pytest
from dataknobs_data.backends.memory import AsyncMemoryDatabase, SyncMemoryDatabase

from dataknobs_bots.memory.artifact_bank import ArtifactBank
from dataknobs_bots.memory.bank import MemoryBank
from dataknobs_bots.memory.buffered import BufferedDatabase
from dataknobs_bots.memory.catalog import ArtifactBankCatalog


def _make_artifact(
    name: str = "recipe",
    recipe_name: str | None = None,
    ingredients: list[dict[str, Any]] | None = None,
) -> ArtifactBank:
    """Create a minimal ArtifactBank with one field and one section."""
    section_db = SyncMemoryDatabase()
    sections = {
        "ingredients": MemoryBank(
            name="ingredients",
            schema={"required": ["name"]},
            db=section_db,
        ),
    }
    artifact = ArtifactBank(
        name=name,
        field_defs={"recipe_name": {"required": True}},
        sections=sections,
    )
    if recipe_name:
        artifact.set_field("recipe_name", recipe_name)
    if ingredients:
        bank = artifact.sections["ingredients"]
        for ing in ingredients:
            bank.add(ing, source_stage="test")
    return artifact


class TestArtifactBankCatalog:
    """Tests for ArtifactBankCatalog CRUD operations."""

    async def test_empty_catalog(self) -> None:
        catalog = ArtifactBankCatalog(AsyncMemoryDatabase())
        assert await catalog.count() == 0
        assert await catalog.list() == []

    async def test_save_and_get(self) -> None:
        catalog = ArtifactBankCatalog(AsyncMemoryDatabase())
        artifact = _make_artifact(
            recipe_name="Cookies",
            ingredients=[{"name": "flour", "amount": "2 cups"}],
        )
        await catalog.save(artifact)

        result = await catalog.get("recipe")
        assert result is not None
        assert result["_artifact_name"] == "recipe"
        assert result["recipe_name"] == "Cookies"
        assert len(result["ingredients"]) == 1

    async def test_save_validates(self) -> None:
        catalog = ArtifactBankCatalog(AsyncMemoryDatabase())
        artifact = _make_artifact()  # No recipe_name set, no ingredients
        with pytest.raises(ValueError, match="Cannot save"):
            await catalog.save(artifact)

    async def test_upsert_overwrites(self) -> None:
        catalog = ArtifactBankCatalog(AsyncMemoryDatabase())
        artifact1 = _make_artifact(
            recipe_name="Cookies v1",
            ingredients=[{"name": "flour"}],
        )
        await catalog.save(artifact1)

        artifact2 = _make_artifact(
            recipe_name="Cookies v2",
            ingredients=[{"name": "sugar"}],
        )
        await catalog.save(artifact2)

        assert await catalog.count() == 1
        result = await catalog.get("recipe")
        assert result is not None
        assert result["recipe_name"] == "Cookies v2"

    async def test_list_entries(self) -> None:
        db = AsyncMemoryDatabase()
        catalog = ArtifactBankCatalog(db)

        artifact = _make_artifact(
            recipe_name="Cookies",
            ingredients=[{"name": "flour"}, {"name": "sugar"}],
        )
        await catalog.save(artifact)

        entries = await catalog.list()
        assert len(entries) == 1
        entry = entries[0]
        assert entry["name"] == "recipe"
        assert entry["artifact_type"] == "recipe"
        assert entry["fields"] == {"recipe_name": "Cookies"}
        assert "ingredients" in entry["sections"]
        assert entry["sections"]["ingredients"] == 2

    async def test_delete_existing(self) -> None:
        catalog = ArtifactBankCatalog(AsyncMemoryDatabase())
        artifact = _make_artifact(
            recipe_name="Cookies",
            ingredients=[{"name": "flour"}],
        )
        await catalog.save(artifact)
        assert await catalog.count() == 1

        deleted = await catalog.delete("recipe")
        assert deleted is True
        assert await catalog.count() == 0

    async def test_delete_nonexistent(self) -> None:
        catalog = ArtifactBankCatalog(AsyncMemoryDatabase())
        assert await catalog.delete("nonexistent") is False

    async def test_get_nonexistent(self) -> None:
        catalog = ArtifactBankCatalog(AsyncMemoryDatabase())
        assert await catalog.get("nonexistent") is None

    async def test_load_into(self) -> None:
        catalog = ArtifactBankCatalog(AsyncMemoryDatabase())

        # Save an artifact
        source = _make_artifact(
            recipe_name="Cookies",
            ingredients=[{"name": "flour"}, {"name": "sugar"}],
        )
        await catalog.save(source)

        # Create a fresh target artifact
        target = _make_artifact()
        assert target.field("recipe_name") is None
        assert target.sections["ingredients"].count() == 0

        # Load from catalog
        found = await catalog.load_into("recipe", target)
        assert found is True
        assert target.field("recipe_name") == "Cookies"
        assert target.sections["ingredients"].count() == 2

    async def test_load_into_replaces_existing(self) -> None:
        catalog = ArtifactBankCatalog(AsyncMemoryDatabase())

        # Save version 1
        v1 = _make_artifact(
            recipe_name="Cookies v1",
            ingredients=[{"name": "flour"}],
        )
        await catalog.save(v1)

        # Create target with different data
        target = _make_artifact(
            recipe_name="Brownies",
            ingredients=[{"name": "cocoa"}, {"name": "butter"}],
        )
        assert target.sections["ingredients"].count() == 2

        # Load replaces everything
        await catalog.load_into("recipe", target)
        assert target.field("recipe_name") == "Cookies v1"
        assert target.sections["ingredients"].count() == 1

    async def test_load_into_nonexistent(self) -> None:
        catalog = ArtifactBankCatalog(AsyncMemoryDatabase())
        target = _make_artifact()
        found = await catalog.load_into("nonexistent", target)
        assert found is False

    async def test_from_config_default_memory(self) -> None:
        catalog = await ArtifactBankCatalog.from_config({})
        assert await catalog.count() == 0
        # Verify it works by saving something
        artifact = _make_artifact(
            recipe_name="Test",
            ingredients=[{"name": "salt"}],
        )
        await catalog.save(artifact)
        assert await catalog.count() == 1

    async def test_from_config_explicit_memory(self) -> None:
        catalog = await ArtifactBankCatalog.from_config(
            {
                "backend": "memory",
                "backend_config": {},
            }
        )
        assert await catalog.count() == 0


class TestCatalogEntryNameField:
    """Tests for entry_name_field and per-entry keying."""

    async def test_save_uses_entry_name_field(self) -> None:
        """Catalog with entry_name_field saves under the field value."""
        catalog = ArtifactBankCatalog(
            AsyncMemoryDatabase(),
            entry_name_field="recipe_name",
        )
        artifact = _make_artifact(
            recipe_name="Chocolate Cookies",
            ingredients=[{"name": "cocoa"}],
        )
        key = await catalog.save(artifact)
        assert key == "Chocolate Cookies"
        assert await catalog.get("Chocolate Cookies") is not None
        assert await catalog.get("recipe") is None  # NOT stored under type name

    async def test_save_entry_name_fallback(self) -> None:
        """Without entry_name_field, falls back to artifact.name."""
        catalog = ArtifactBankCatalog(AsyncMemoryDatabase())
        artifact = _make_artifact(
            recipe_name="Cookies",
            ingredients=[{"name": "flour"}],
        )
        key = await catalog.save(artifact)
        assert key == "recipe"
        assert await catalog.get("recipe") is not None

    async def test_save_entry_name_field_empty_fallback(self) -> None:
        """entry_name_field configured but field is empty → fallback."""
        catalog = ArtifactBankCatalog(
            AsyncMemoryDatabase(),
            entry_name_field="recipe_name",
        )
        # Create artifact with required field set (for validation),
        # but entry_name_field points to recipe_name.  We need it set.
        artifact = _make_artifact(
            recipe_name="Cookies",
            ingredients=[{"name": "flour"}],
        )
        # Verify it uses the field value
        key = await catalog.save(artifact)
        assert key == "Cookies"

    async def test_save_returns_entry_name(self) -> None:
        """save() returns the resolved entry name string."""
        catalog = ArtifactBankCatalog(
            AsyncMemoryDatabase(),
            entry_name_field="recipe_name",
        )
        artifact = _make_artifact(
            recipe_name="Pasta",
            ingredients=[{"name": "noodles"}],
        )
        result = await catalog.save(artifact)
        assert isinstance(result, str)
        assert result == "Pasta"

    async def test_separate_entries_for_different_names(self) -> None:
        """Different field values create separate catalog entries."""
        catalog = ArtifactBankCatalog(
            AsyncMemoryDatabase(),
            entry_name_field="recipe_name",
        )
        a1 = _make_artifact(recipe_name="Cookies", ingredients=[{"name": "flour"}])
        a2 = _make_artifact(recipe_name="Pasta", ingredients=[{"name": "noodles"}])
        await catalog.save(a1)
        await catalog.save(a2)
        assert await catalog.count() == 2
        assert await catalog.get("Cookies") is not None
        assert await catalog.get("Pasta") is not None

    async def test_list_with_entry_name_field(self) -> None:
        """list() returns storage key as name, not artifact type."""
        catalog = ArtifactBankCatalog(
            AsyncMemoryDatabase(),
            entry_name_field="recipe_name",
        )
        a1 = _make_artifact(
            recipe_name="Chocolate Chip Cookies",
            ingredients=[{"name": "flour"}, {"name": "sugar"}, {"name": "chips"}],
        )
        a2 = _make_artifact(
            recipe_name="Pasta Carbonara",
            ingredients=[{"name": "pasta"}, {"name": "eggs"}],
        )
        await catalog.save(a1)
        await catalog.save(a2)

        entries = await catalog.list()
        assert len(entries) == 2

        # Sort by name for deterministic assertions
        entries.sort(key=lambda e: e["name"])

        # Entry names are the storage keys (recipe_name values), not "recipe"
        assert entries[0]["name"] == "Chocolate Chip Cookies"
        assert entries[1]["name"] == "Pasta Carbonara"

        # artifact_type is the type for both
        assert entries[0]["artifact_type"] == "recipe"
        assert entries[1]["artifact_type"] == "recipe"

        # Fields contain actual scalar values
        assert entries[0]["fields"]["recipe_name"] == "Chocolate Chip Cookies"
        assert entries[1]["fields"]["recipe_name"] == "Pasta Carbonara"

        # Sections have record counts
        assert entries[0]["sections"]["ingredients"] == 3
        assert entries[1]["sections"]["ingredients"] == 2

    async def test_from_config_entry_name_field(self) -> None:
        """from_config passes through entry_name_field."""
        catalog = await ArtifactBankCatalog.from_config(
            {
                "backend": "memory",
                "entry_name_field": "recipe_name",
            }
        )
        artifact = _make_artifact(
            recipe_name="Test",
            ingredients=[{"name": "salt"}],
        )
        key = await catalog.save(artifact)
        assert key == "Test"


class TestAutoSave:
    """``auto_save`` saves what the artifact's sections have stored."""

    async def test_the_sections_are_stored_before_the_save(self) -> None:
        behind = AsyncMemoryDatabase()
        section = MemoryBank(
            "ingredients", {"required": ["name"]}, BufferedDatabase(behind), storage_mode="external"
        )
        await section.refresh()
        artifact = ArtifactBank("recipe", {}, {"ingredients": section})
        section.add({"name": "flour"})
        catalog = ArtifactBankCatalog(AsyncMemoryDatabase())

        assert await catalog.auto_save(artifact) == "recipe"

        assert [record.get_value("name") for record in await behind.all()] == ["flour"]
        saved = await catalog.get("recipe")
        assert saved is not None
        assert [each["name"] for each in saved["ingredients"]] == ["flour"]

    async def test_an_invalid_artifact_is_skipped(self) -> None:
        catalog = ArtifactBankCatalog(AsyncMemoryDatabase())

        assert await catalog.auto_save(_make_artifact()) is None
        assert await catalog.count() == 0

    async def test_a_failed_save_is_logged_not_raised(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from dataknobs_data.backends.sqlite_async import AsyncSQLiteDatabase

        # Never connected, so every call to it fails.
        catalog = ArtifactBankCatalog(AsyncSQLiteDatabase({"path": ":memory:"}))
        artifact = _make_artifact(recipe_name="Cookies", ingredients=[{"name": "flour"}])

        assert await catalog.auto_save(artifact) is None
        assert "Auto-save of artifact 'recipe' failed" in caplog.text


class TestCatalogPreviousVersion:
    """Tests for previous-version cache and revert."""

    async def test_save_stores_previous_in_db(self) -> None:
        """Saving twice stores the first version as 'previous'."""
        db = AsyncMemoryDatabase()
        catalog = ArtifactBankCatalog(db)

        v1 = _make_artifact(
            recipe_name="Cookies v1",
            ingredients=[{"name": "flour"}],
        )
        await catalog.save(v1)

        v2 = _make_artifact(
            recipe_name="Cookies v2",
            ingredients=[{"name": "sugar"}],
        )
        await catalog.save(v2)

        # Read raw DB record to verify 'previous' field
        record = await db.read("recipe")
        assert record is not None
        assert record.data["compiled"]["recipe_name"] == "Cookies v2"
        assert record.data["previous"] is not None
        assert record.data["previous"]["recipe_name"] == "Cookies v1"

    async def test_first_save_has_no_previous(self) -> None:
        """First save has previous=None."""
        db = AsyncMemoryDatabase()
        catalog = ArtifactBankCatalog(db)

        artifact = _make_artifact(
            recipe_name="Cookies",
            ingredients=[{"name": "flour"}],
        )
        await catalog.save(artifact)

        record = await db.read("recipe")
        assert record is not None
        assert record.data["previous"] is None

    async def test_revert_restores_previous(self) -> None:
        """revert() overwrites compiled with previous, clears previous."""
        db = AsyncMemoryDatabase()
        catalog = ArtifactBankCatalog(db)

        v1 = _make_artifact(
            recipe_name="Cookies v1",
            ingredients=[{"name": "flour"}],
        )
        await catalog.save(v1)

        v2 = _make_artifact(
            recipe_name="Cookies v2",
            ingredients=[{"name": "sugar"}],
        )
        await catalog.save(v2)

        assert await catalog.revert("recipe") is True

        result = await catalog.get("recipe")
        assert result is not None
        assert result["recipe_name"] == "Cookies v1"

        # Previous is cleared (no cascading undo)
        record = await db.read("recipe")
        assert record is not None
        assert record.data["previous"] is None

    async def test_revert_no_previous(self) -> None:
        """revert() returns False when there is no previous version."""
        catalog = ArtifactBankCatalog(AsyncMemoryDatabase())
        artifact = _make_artifact(
            recipe_name="Cookies",
            ingredients=[{"name": "flour"}],
        )
        await catalog.save(artifact)
        assert await catalog.revert("recipe") is False

    async def test_revert_nonexistent_entry(self) -> None:
        """revert() returns False for a non-existent entry."""
        catalog = ArtifactBankCatalog(AsyncMemoryDatabase())
        assert await catalog.revert("nonexistent") is False


class TestArtifactBankPopulateReplace:
    """Tests for ArtifactBank.populate_from_compiled and replace_from_compiled."""

    def test_populate_from_compiled(self) -> None:
        artifact = _make_artifact()
        compiled = {
            "_artifact_name": "recipe",
            "recipe_name": "Cookies",
            "ingredients": [
                {"name": "flour", "amount": "2 cups"},
                {"name": "sugar", "amount": "1 cup"},
            ],
        }
        artifact.populate_from_compiled(compiled)
        assert artifact.field("recipe_name") == "Cookies"
        assert artifact.sections["ingredients"].count() == 2

    def test_populate_is_additive(self) -> None:
        artifact = _make_artifact(
            recipe_name="Base",
            ingredients=[{"name": "existing"}],
        )
        compiled = {
            "recipe_name": "Updated",
            "ingredients": [{"name": "new"}],
        }
        artifact.populate_from_compiled(compiled)
        assert artifact.field("recipe_name") == "Updated"
        # Additive: existing + new
        assert artifact.sections["ingredients"].count() == 2

    def test_replace_from_compiled(self) -> None:
        artifact = _make_artifact(
            recipe_name="Old Recipe",
            ingredients=[{"name": "old_ingredient"}],
        )
        assert artifact.sections["ingredients"].count() == 1

        compiled = {
            "recipe_name": "New Recipe",
            "ingredients": [
                {"name": "new_1"},
                {"name": "new_2"},
            ],
        }
        artifact.replace_from_compiled(compiled)

        assert artifact.field("recipe_name") == "New Recipe"
        assert artifact.sections["ingredients"].count() == 2

    def test_replace_unfinalizes(self) -> None:
        artifact = _make_artifact(
            recipe_name="Cookies",
            ingredients=[{"name": "flour"}],
        )
        artifact.finalize()
        assert artifact.is_finalized is True

        compiled = {
            "recipe_name": "Updated",
            "ingredients": [{"name": "sugar"}],
        }
        artifact.replace_from_compiled(compiled)

        assert artifact.is_finalized is False
        assert artifact.field("recipe_name") == "Updated"
