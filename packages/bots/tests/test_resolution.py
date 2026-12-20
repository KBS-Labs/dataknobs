"""Resource resolution against real environments, factories and backends.

Every test builds the resource it names, so a factory the resolver cannot call
fails here rather than at the first deployment.
"""

import asyncio
import re
from pathlib import Path

import numpy as np
import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import TestServer
from dataknobs_bots.config import (
    BotResourceResolver,
    create_bot_resolver,
    register_database_factory,
    register_embedding_factory,
    register_llm_factory,
    register_vector_store_factory,
)
from dataknobs_config import BindingResolverError, ConfigBindingResolver, EnvironmentConfig
from dataknobs_data import Record
from dataknobs_data.backends.memory import AsyncMemoryDatabase
from dataknobs_data.vector.stores.memory import MemoryVectorStore
from dataknobs_llm import EchoProvider
from dataknobs_llm.llm import HuggingFaceProvider

RESOURCES = {
    "llm_providers": {"default": {"provider": "echo", "model": "chat", "temperature": 0.2}},
    "databases": {"conversations": {"backend": "memory"}},
    "vector_stores": {"knowledge": {"backend": "memory", "dimensions": 8}},
    "embedding_providers": {"default": {"provider": "echo", "model": "embed", "dimensions": 8}},
}

#: Resource type, logical name, and the class each must resolve to.
EXPECTED = [
    ("llm_providers", "default", EchoProvider),
    ("databases", "conversations", AsyncMemoryDatabase),
    ("vector_stores", "knowledge", MemoryVectorStore),
    ("embedding_providers", "default", EchoProvider),
]


@pytest.fixture
def environment() -> EnvironmentConfig:
    return EnvironmentConfig(name="test", resources=RESOURCES)


@pytest.fixture
def resolver(environment: EnvironmentConfig) -> BotResourceResolver:
    return BotResourceResolver(environment)


class TestCreateBotResolver:
    @pytest.mark.parametrize(("resource_type", "name", "expected"), EXPECTED)
    def test_every_default_factory_builds_its_resource(
        self, environment: EnvironmentConfig, resource_type: str, name: str, expected: type
    ) -> None:
        resolver = create_bot_resolver(environment)
        assert isinstance(resolver.resolve(resource_type, name), expected)

    @pytest.mark.parametrize(("resource_type", "name", "expected"), EXPECTED)
    async def test_every_default_factory_builds_its_resource_async(
        self, environment: EnvironmentConfig, resource_type: str, name: str, expected: type
    ) -> None:
        resolver = create_bot_resolver(environment)
        assert isinstance(await resolver.resolve_async(resource_type, name), expected)

    def test_registers_exactly_the_four_resource_types(
        self, environment: EnvironmentConfig
    ) -> None:
        registered = create_bot_resolver(environment).get_registered_types()
        assert sorted(registered) == sorted(RESOURCES)

    def test_no_defaults_registers_nothing(self, environment: EnvironmentConfig) -> None:
        resolver = create_bot_resolver(environment, register_defaults=False)
        assert resolver.get_registered_types() == []

    @pytest.mark.parametrize(
        ("resolve", "expected"), [(True, "from-env"), (False, "${ACME_MODEL}")]
    )
    def test_env_vars_are_resolved_unless_declined(
        self, monkeypatch: pytest.MonkeyPatch, resolve: bool, expected: str
    ) -> None:
        monkeypatch.setenv("ACME_MODEL", "from-env")
        env = EnvironmentConfig(
            name="test",
            resources={
                "llm_providers": {"default": {"provider": "echo", "model": "${ACME_MODEL}"}}
            },
        )
        llm = create_bot_resolver(env, resolve_env_vars=resolve).resolve("llm_providers", "default")
        assert llm.config.model == expected


@pytest.mark.parametrize(
    ("register", "resource_type", "name", "expected"),
    [
        (register_llm_factory, *EXPECTED[0]),
        (register_database_factory, *EXPECTED[1]),
        (register_vector_store_factory, *EXPECTED[2]),
        (register_embedding_factory, *EXPECTED[3]),
    ],
)
def test_a_factory_registered_alone_builds_its_resource(
    environment: EnvironmentConfig, register, resource_type: str, name: str, expected: type
) -> None:
    resolver = ConfigBindingResolver(environment)
    register(resolver)
    assert resolver.get_registered_types() == [resource_type]
    assert isinstance(resolver.resolve(resource_type, name), expected)


class TestBotResourceResolver:
    async def test_get_llm_is_ready_to_complete(self, resolver: BotResourceResolver) -> None:
        llm = await resolver.get_llm("default")
        assert llm.is_initialized
        assert llm.config.temperature == 0.2
        assert "hello" in (await llm.complete("hello")).content

    async def test_get_llm_applies_overrides(self, resolver: BotResourceResolver) -> None:
        llm = await resolver.get_llm("default", use_cache=False, temperature=0.9)
        assert (llm.config.model, llm.config.temperature) == ("chat", 0.9)

    async def test_get_embedding_provider_is_ready_to_embed(
        self, resolver: BotResourceResolver
    ) -> None:
        embedder = await resolver.get_embedding_provider("default")
        assert embedder.is_initialized
        assert len(await embedder.embed("hello")) == 8

    async def test_get_database_is_ready_to_write(self, resolver: BotResourceResolver) -> None:
        db = await resolver.get_database("conversations")
        record_id = await db.create(Record({"text": "hello"}))
        again = await resolver.get_database("conversations")
        assert (await again.read(record_id)).get_value("text") == "hello"

    async def test_get_vector_store_is_ready_to_search(self, resolver: BotResourceResolver) -> None:
        store = await resolver.get_vector_store("knowledge")
        await store.add_vectors(np.ones((1, 8), dtype=np.float32), ids=["a"])
        assert [hit[0] for hit in await store.search(np.ones(8, dtype=np.float32), k=1)] == ["a"]

    @pytest.mark.parametrize("method", ["get_llm", "get_embedding_provider"])
    async def test_a_cached_provider_is_initialized_once(
        self, resolver: BotResourceResolver, method: str
    ) -> None:
        first = await getattr(resolver, method)("default")
        second = await getattr(resolver, method)("default")
        assert second is first
        assert first.init_count == 1

    async def test_a_closed_provider_is_initialized_again(
        self, resolver: BotResourceResolver
    ) -> None:
        llm = await resolver.get_llm("default")
        await llm.close()
        again = await resolver.get_llm("default")
        assert again is llm
        assert again.is_initialized

    async def test_clear_cache_is_per_type_or_whole(self, resolver: BotResourceResolver) -> None:
        llm = await resolver.get_llm("default")
        db = await resolver.get_database("conversations")

        resolver.clear_cache("llm_providers")
        assert await resolver.get_llm("default") is not llm
        assert await resolver.get_database("conversations") is db

        resolver.clear_cache()
        assert await resolver.get_database("conversations") is not db

    async def test_an_unknown_setting_is_named_on_the_cause(self) -> None:
        env = EnvironmentConfig(
            name="test",
            resources={
                "llm_providers": {"default": {"provider": "echo", "model": "m", "temprature": 1}}
            },
        )
        with pytest.raises(BindingResolverError) as caught:
            await BotResourceResolver(env).get_llm("default")
        assert "temprature" in str(caught.value.__cause__)

    def test_exposes_its_environment_and_types(
        self, resolver: BotResourceResolver, environment: EnvironmentConfig
    ) -> None:
        assert resolver.environment is environment
        assert isinstance(resolver.resolver, ConfigBindingResolver)
        assert "environment='test'" in repr(resolver)
        assert "llm_providers" in repr(resolver)


async def test_getting_a_cached_provider_again_keeps_its_open_session() -> None:
    """A second ``initialize`` would open a session and leave the first unclosed.

    HuggingFace, because its ``initialize`` opens a session and sends nothing.
    """
    settings = {"provider": "huggingface", "model": "m", "api_key": "unused"}
    env = EnvironmentConfig(name="test", resources={"llm_providers": {"default": settings}})
    resolver = BotResourceResolver(env)
    llm = await resolver.get_llm("default")
    assert isinstance(llm, HuggingFaceProvider)
    session = llm._session
    try:
        await resolver.get_llm("default")
        assert llm._session is session
    finally:
        await llm.close()
    assert session.closed


@pytest.mark.parametrize(
    ("resource_type", "method"),
    [("llm_providers", "get_llm"), ("embedding_providers", "get_embedding_provider")],
)
async def test_concurrent_callers_share_one_started_provider(
    resource_type: str, method: str
) -> None:
    """Each start lists the server's models once, so the requests count the starts.

    Ollama, because its ``initialize`` waits on the server between opening a
    session and being initialized, which is where a second caller gets in.
    """
    starts = 0

    async def tags(_request: web.Request) -> web.Response:
        nonlocal starts
        starts += 1
        await asyncio.sleep(0.01)
        return web.json_response({"models": [{"name": "m"}]})

    app = web.Application()
    app.router.add_get("/api/tags", tags)
    async with TestServer(app) as server:
        api_base = str(server.make_url("/")).rstrip("/")
        settings = {"provider": "ollama", "model": "m", "api_base": api_base}
        env = EnvironmentConfig(name="test", resources={resource_type: {"default": settings}})
        resolver = BotResourceResolver(env)
        first, *others = await asyncio.gather(
            *(getattr(resolver, method)("default") for _ in range(3))
        )
        await first.close()
    assert all(other is first for other in others)
    assert starts == 1


class _SlowStartingStore(MemoryVectorStore):
    """A memory store that suspends while starting, as one opening a pool does."""

    starts = 0

    async def initialize(self) -> None:
        if not self._initialized:
            self.starts += 1
            await asyncio.sleep(0)
        await super().initialize()


class _SlowStartingDatabase(AsyncMemoryDatabase):
    """A memory database that suspends while connecting, as a networked one does."""

    starts = 0
    _connected = False

    async def connect(self) -> None:
        if not self._connected:
            self.starts += 1
            await asyncio.sleep(0)
            await super().connect()
            self._connected = True


@pytest.mark.parametrize(
    ("resource_type", "name", "method", "store_type"),
    [
        ("vector_stores", "knowledge", "get_vector_store", _SlowStartingStore),
        ("databases", "conversations", "get_database", _SlowStartingDatabase),
    ],
)
async def test_concurrent_callers_share_one_started_store(
    resolver: BotResourceResolver, resource_type: str, name: str, method: str, store_type: type
) -> None:
    resolver.resolver.register_factory(resource_type, lambda **settings: store_type(settings))
    first, *others = await asyncio.gather(*(getattr(resolver, method)(name) for _ in range(3)))
    assert isinstance(first, store_type)
    assert all(other is first for other in others)
    assert first.starts == 1


async def test_a_failed_start_is_tried_again_by_the_next_caller() -> None:
    """One caller's failure neither blocks the next nor passes as started."""
    settings = {"provider": "echo", "model": "m"}

    class FailsOnce(EchoProvider):
        attempts = 0

        async def initialize(self) -> None:
            self.attempts += 1
            if self.attempts == 1:
                await asyncio.sleep(0)
                raise ConnectionError("not up yet")
            await super().initialize()

    env = EnvironmentConfig(name="test", resources={"llm_providers": {"default": settings}})
    resolver = BotResourceResolver(env)
    provider = FailsOnce({"provider": "echo", "model": "m"})
    resolver.resolver.register_factory("llm_providers", lambda **_settings: provider)
    failed, started = await asyncio.gather(
        resolver.get_llm("default"), resolver.get_llm("default"), return_exceptions=True
    )
    assert isinstance(failed, ConnectionError)
    assert started is provider
    assert provider.is_initialized


_DOCS = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "page",
    [
        "packages/bots/README.md",
        "packages/bots/docs/configuration.md",
        "packages/bots/docs/migration.md",
        "docs/packages/bots/guides/environment-aware.md",
    ],
)
def test_documented_provider_resources_resolve(page: str) -> None:
    """Every provider an environment example declares can be built as written."""
    built = 0
    for block in re.findall(r"^```yaml\n(.*?)^```", (_DOCS / page).read_text(), re.M | re.S):
        if not re.search(r"^resources:", block, re.M):
            continue
        for document in yaml.safe_load_all(block):
            resources = document.get("resources") if isinstance(document, dict) else None
            for resource_type in ("llm_providers", "embedding_providers"):
                for name, config in ((resources or {}).get(resource_type) or {}).items():
                    env = EnvironmentConfig(name="docs", resources={resource_type: {name: config}})
                    provider = create_bot_resolver(env, resolve_env_vars=False).resolve(
                        resource_type, name
                    )
                    assert provider.config.model == config["model"]
                    built += 1
    assert built, f"{page} no longer declares a provider resource"
