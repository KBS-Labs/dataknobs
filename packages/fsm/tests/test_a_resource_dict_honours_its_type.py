"""A resource given as a dict is built from its ``type``, as a config file's is.

``ResourceManager.register_from_dict`` --- reached through ``register_resource``
on all three FSM classes and through ``SimpleFSM(resources=...)`` --- turned
every dict into a provider handing out the dict's ``data`` key, whatever the
dict said. A dict naming ``type: database`` and a connection was registered
without complaint and then handed ``{}`` to every state that acquired it. The
docstrings promising typed construction even spelled the type in upper case,
which the configuration schema has never accepted.

Now a dict carrying ``type`` is one resource entry of a configuration file,
checked by the same model and built by the same function, so the two cannot
disagree; a dict without ``type`` is static data and nothing else.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

import pytest

from dataknobs_common.exceptions import ConfigurationError

from dataknobs_fsm.api.advanced import AdvancedFSM
from dataknobs_fsm.api.async_simple import AsyncSimpleFSM
from dataknobs_fsm.api.simple import SimpleFSM
from dataknobs_fsm.config.builder import build_fsm
from dataknobs_fsm.resources.filesystem import FileSystemResource
from dataknobs_fsm.resources.manager import ResourceManager

import _resource_fixtures as fixtures

STRICT = f"{fixtures.__name__}:StrictSignatureResource"


@pytest.fixture(autouse=True)
def _reset_instantiation_counter() -> Iterator[None]:
    fixtures.reset_instantiations()
    yield


@pytest.fixture
def manager() -> Iterator[ResourceManager]:
    resources = ResourceManager()
    yield resources
    resources.close()


def _fsm_config(resources: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "name": "typed",
        "main_network": "main",
        "resources": resources,
        "networks": [
            {
                "name": "main",
                "states": [{"name": "start", "is_start": True}, {"name": "end", "is_end": True}],
                "arcs": [{"from": "start", "to": "end", "name": "go"}],
            }
        ],
    }


def test_a_custom_type_builds_the_named_provider(manager: ResourceManager) -> None:
    manager.register_from_dict(
        "strict", {"type": "custom", "config": {"class": STRICT, "param1": "set"}}
    )

    provider = manager.get_provider("strict")
    assert isinstance(provider, fixtures.StrictSignatureResource)
    assert provider.name == "strict"
    assert provider.param1 == "set"


def test_a_builtin_type_builds_its_provider(manager: ResourceManager, tmp_path: Path) -> None:
    manager.register_from_dict(
        "files", {"type": "filesystem", "config": {"base_path": str(tmp_path)}}
    )

    provider = manager.get_provider("files")
    assert isinstance(provider, FileSystemResource)
    assert provider.base_path == tmp_path


def test_a_dict_and_a_config_file_build_the_same_provider(
    manager: ResourceManager, tmp_path: Path
) -> None:
    entry = {"type": "filesystem", "config": {"base_path": str(tmp_path)}}
    core = build_fsm(_fsm_config([{"name": "files", **entry}]))
    try:
        configured = core.resource_manager.get_provider("files")
    finally:
        core.resource_manager.close()

    manager.register_from_dict("files", entry)

    from_dict = manager.get_provider("files")
    assert type(from_dict) is type(configured)
    assert from_dict.base_path == configured.base_path


@pytest.mark.parametrize(
    ("entry", "complaint"),
    [
        ({"type": "DATABASE"}, "type"),
        ({"type": "memory", "data": {}}, "type"),
        ({"type": "database", "backend": "postgres"}, "backend"),
        ({"type": "custom", "config": {"class": STRICT}, "name": "other"}, "other"),
    ],
    ids=["upper-case-type", "unknown-type", "parameters-at-the-top", "a-second-name"],
)
def test_a_typed_dict_the_schema_refuses_is_refused_by_name(
    manager: ResourceManager, entry: dict[str, Any], complaint: str
) -> None:
    with pytest.raises(ValueError, match="'db'") as raised:
        manager.register_from_dict("db", entry)

    assert complaint in str(raised.value)
    assert manager.get_provider("db") is None


@pytest.mark.parametrize(
    ("entry", "complaint"),
    [
        ({"type": "llm"}, "'llm'"),
        ({"type": "vector_store"}, "'vector_store'"),
        ({"type": "custom", "config": {}}, "class"),
        ({"type": "custom", "config": {"class": "no_such_module:Nope"}}, "no_such_module"),
        ({"type": "http", "config": {}}, "base_url"),
    ],
    ids=["llm", "vector-store", "custom-without-class", "unimportable-class", "missing-argument"],
)
def test_a_typed_dict_that_cannot_be_built_is_refused_by_name(
    manager: ResourceManager, entry: dict[str, Any], complaint: str
) -> None:
    """The schema accepts these; building them fails. The failure names the resource."""
    with pytest.raises(ValueError, match="'db'") as raised:
        manager.register_from_dict("db", entry)

    assert complaint in str(raised.value)
    assert "ResourceType." not in str(raised.value)
    assert manager.get_provider("db") is None


@pytest.mark.parametrize(
    ("entry", "cause"),
    [
        ({"type": "custom", "config": {"class": "no_such_module:Nope"}}, ConfigurationError),
        ({"type": "http", "config": {}}, TypeError),
    ],
    ids=["unimportable-class", "missing-argument"],
)
def test_a_build_failure_keeps_its_original_as_the_cause(
    manager: ResourceManager, entry: dict[str, Any], cause: type[Exception]
) -> None:
    with pytest.raises(ValueError, match="'db'") as raised:
        manager.register_from_dict("db", entry)

    assert isinstance(raised.value.__cause__, cause)


@pytest.mark.parametrize(
    "entry",
    [
        {"name": "db", "type": "custom", "config": {"class": STRICT}},
        {"name": "db", "data": {"k": "v"}},
    ],
    ids=["typed", "untyped"],
)
def test_a_dict_naming_its_own_registration_is_accepted(
    manager: ResourceManager, entry: dict[str, Any]
) -> None:
    """A configuration file's entry, copied with its ``name``, registers as is."""
    manager.register_from_dict("db", entry)

    assert manager.get_provider("db") is not None


def test_an_untyped_dict_naming_another_resource_is_refused(manager: ResourceManager) -> None:
    with pytest.raises(ValueError, match=r"'db'.*'other'"):
        manager.register_from_dict("db", {"name": "other", "data": {}})


def test_a_resource_configuration_that_is_not_a_dict_is_refused_by_name(
    manager: ResourceManager,
) -> None:
    with pytest.raises(TypeError, match=r"'db'.*object"):
        manager.register_from_dict("db", object())  # type: ignore[arg-type]


class _Handle(fixtures.ConformingResource):
    """A provider whose resource a transform can recognise."""

    def acquire(self, **kwargs: Any) -> Any:
        return f"handle from {self.name}"


def test_a_state_acquires_the_provider_a_typed_dict_built() -> None:
    """What the dict said was lost at acquisition: a transform got ``{}``."""
    received: list[Any] = []

    def read(data: Any, ctx: Any) -> Any:
        received.append(ctx.require_resource("db"))
        return data

    config = {
        "name": "acquires",
        "states": [
            {
                "name": "start",
                "is_start": True,
                "arcs": [
                    {
                        "target": "done",
                        "transform": {"type": "registered", "name": "read"},
                        "resources": ["db"],
                    }
                ],
            },
            {"name": "done", "is_end": True},
        ],
    }
    fsm = SimpleFSM(
        config,
        resources={"db": {"type": "custom", "config": {"class": f"{__name__}:_Handle"}}},
        custom_functions={"read": read},
    )
    try:
        result = fsm.process({"id": 1})
    finally:
        fsm.close()

    assert result["success"], result
    assert received == ["handle from db"]


def test_an_untyped_dict_is_static_data(manager: ResourceManager) -> None:
    manager.register_from_dict("props", {"data": {"k": "v"}})

    assert manager.acquire("props", "owner") == {"k": "v"}
    manager.release("props", "owner")


def test_an_untyped_dict_with_other_keys_is_refused(manager: ResourceManager) -> None:
    """Those keys were dropped without a word, like a ``type`` was."""
    with pytest.raises(ValueError, match=r"'db'.*'url'"):
        manager.register_from_dict("db", {"url": "postgres://localhost/db", "data": {}})

    assert manager.get_provider("db") is None


def test_simple_fsm_builds_a_typed_constructor_resource() -> None:
    fsm = SimpleFSM(
        _fsm_config([]),
        resources={"strict": {"type": "custom", "config": {"class": STRICT, "param1": "p"}}},
    )
    try:
        provider = fsm._resource_manager.get_provider("strict")
        assert isinstance(provider, fixtures.StrictSignatureResource)
        assert provider.param1 == "p"
    finally:
        fsm.close()


def test_register_resource_builds_a_typed_dict() -> None:
    core = build_fsm(_fsm_config([]))
    fsm = AdvancedFSM(core)
    try:
        fsm.register_resource("strict", {"type": "custom", "config": {"class": STRICT}})
        assert isinstance(
            core.resource_manager.get_provider("strict"), fixtures.StrictSignatureResource
        )
    finally:
        fsm.close()


class _Closes(fixtures.ConformingResource):
    """A configured provider that records being closed."""

    closed: ClassVar[list[str]] = []

    def close(self) -> None:
        _Closes.closed.append(self.name)


@pytest.mark.parametrize("api", [SimpleFSM, AsyncSimpleFSM], ids=["sync", "async"])
def test_a_constructor_resource_that_cannot_be_built_fails_the_constructor(api: type) -> None:
    """It was logged as a warning and the FSM was built without it.

    The missing resource surfaced only when a state asked for it. Now the
    constructor raises, naming the resource --- and, because a caller who gets
    an exception has no FSM to close, it first closes the providers the
    configuration had opened.
    """
    _Closes.closed.clear()
    config = _fsm_config(
        [{"name": "configured", "type": "custom", "config": {"class": f"{__name__}:_Closes"}}]
    )

    with pytest.raises(ValueError, match="'db'"):
        api(config, resources={"db": {"type": "memory"}})

    assert _Closes.closed == ["configured"]
