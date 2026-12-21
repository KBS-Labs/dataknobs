"""A resource declared in the configuration is built once, and closed.

Building the FSM registers every configured resource with the built FSM's own
resource manager. ``AsyncSimpleFSM`` --- and ``SimpleFSM``, which borrows its
manager --- then made a second ``ResourceManager`` and built every configured
resource again into it. Runs and teardown used only the second, so each
configured provider existed twice and the first was never closed: for a
database resource, a connection opened at construction and held until garbage
collection. ``AdvancedFSM`` was never affected; it uses the FSM's own manager.

A real provider class, named in the configuration the way a consumer names
one, so the count is of what the builder really constructs.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from dataknobs_fsm.api.advanced import AdvancedFSM
from dataknobs_fsm.api.async_simple import AsyncSimpleFSM
from dataknobs_fsm.api.simple import SimpleFSM
from dataknobs_fsm.config.builder import build_fsm
from dataknobs_fsm.resources.base import ResourceHealth, ResourceMetrics, ResourceStatus


class _Recorded:
    """A provider that records each instance built, and whether it closed."""

    built: ClassVar[list[_Recorded]] = []

    def __init__(self, name: str) -> None:
        self.name = name
        self.status = ResourceStatus.IDLE
        self.closed = False
        _Recorded.built.append(self)

    def acquire(self, **kwargs: object) -> object:
        return self.name

    def release(self, resource: Any) -> None:
        pass

    def validate(self, resource: Any) -> bool:
        return True

    def health_check(self) -> ResourceHealth:
        return ResourceHealth.HEALTHY

    def get_metrics(self) -> ResourceMetrics:
        return ResourceMetrics()

    def close(self) -> None:
        self.closed = True


def _config() -> dict[str, Any]:
    return {
        "name": "configured",
        "main_network": "main",
        "resources": [
            {"name": "db", "type": "custom", "config": {"class": f"{__name__}:_Recorded"}},
        ],
        "networks": [
            {
                "name": "main",
                "states": [
                    {"name": "start", "is_start": True, "resources": ["db"]},
                    {"name": "end", "is_end": True},
                ],
                "arcs": [{"from": "start", "to": "end", "name": "go"}],
            }
        ],
    }


@pytest.fixture(autouse=True)
def _fresh_record() -> None:
    _Recorded.built.clear()


def test_simple_fsm_builds_a_configured_resource_once_and_closes_it() -> None:
    fsm = SimpleFSM(_config())
    assert fsm.process({"id": 1})["success"]
    assert fsm.get_resources() == ["db"]

    fsm.close()

    assert len(_Recorded.built) == 1, "the configured resource was built more than once"
    assert _Recorded.built[0].closed


@pytest.mark.asyncio
async def test_async_simple_fsm_builds_a_configured_resource_once_and_closes_it() -> None:
    fsm = AsyncSimpleFSM(_config())
    assert (await fsm.process({"id": 1}))["success"]

    await fsm.close()

    assert len(_Recorded.built) == 1, "the configured resource was built more than once"
    assert _Recorded.built[0].closed


def test_advanced_fsm_builds_a_configured_resource_once_and_closes_it() -> None:
    """The class that was already right, held to the same answer."""
    fsm = AdvancedFSM(build_fsm(_config()))

    fsm.close()

    assert len(_Recorded.built) == 1
    assert _Recorded.built[0].closed


def test_a_constructor_resource_joins_the_configured_ones() -> None:
    """``resources=`` still registers beside what the configuration declares.

    The constructor form builds its own provider from the dict, so the
    configured one is still the only ``_Recorded`` built.
    """
    fsm = SimpleFSM(_config(), resources={"extra": {"data": {"k": "v"}}})

    assert sorted(fsm.get_resources()) == ["db", "extra"]
    fsm.close()
    assert len(_Recorded.built) == 1
    assert _Recorded.built[0].closed
