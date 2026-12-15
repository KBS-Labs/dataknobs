"""``ChromaVectorStore`` runs chromadb in this process, whatever the environment says.

chromadb's ``Settings`` is a pydantic-settings model, so it reads
``CHROMA_*`` from the environment and from ``.env``. ``CHROMA_API_IMPL``
chooses the client's transport, and neither ``chromadb.Client`` nor
``chromadb.PersistentClient`` overrides it. A process that had the variable
set for some other use therefore turned this store into an HTTP client, and
a store configured with a ``persist_path`` stopped writing to that path.

It matters for security as well: the accepted chromadb and orjson advisories
in the root ``osv-scanner.toml`` are accepted because this store does not
reach chromadb's HTTP code. These tests are what hold that claim.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from dataknobs_common.testing import is_chromadb_available

if is_chromadb_available():
    from dataknobs_data.vector.stores.chroma import ChromaVectorStore

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(not is_chromadb_available(), reason="chromadb not installed"),
]


@pytest.mark.parametrize("persistent", [False, True], ids=["ephemeral", "persistent"])
async def test_environment_cannot_select_the_http_client(
    persistent: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The store initializes and round-trips in process with HTTP mode in the environment.

    Only ``CHROMA_API_IMPL`` is set, and the server's host and port are left
    alone on purpose. chromadb keeps one in-memory system per process and
    refuses a later client whose settings differ, so a host left in this
    store's settings would fail every ephemeral-store test that ran after it.
    """
    monkeypatch.setenv("CHROMA_API_IMPL", "chromadb.api.fastapi.FastAPI")

    config = {"dimensions": 2, "collection_name": f"test_in_process_{uuid.uuid4().hex[:8]}"}
    if persistent:
        config["persist_path"] = str(tmp_path / "chroma")
    store = ChromaVectorStore(config)
    await store.initialize()
    try:
        assert store.client.get_settings().chroma_api_impl == "chromadb.api.rust.RustBindingsAPI"
        await store.add_vectors([[1.0, 0.0]], ids=["a"])
        assert await store.count() == 1
        if persistent:
            assert (tmp_path / "chroma" / "chroma.sqlite3").exists()
    finally:
        store.client.delete_collection(name=store.collection_name)
        await store.close()
