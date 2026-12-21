"""One resource that fails to release does not strand the others.

``ResourceManager`` already isolated each *provider* at teardown: a provider
whose ``close`` raises is recorded in ``unclosed_providers`` and the rest are
still closed. The step before that --- handing each acquired resource back ---
had no such isolation, so one provider whose ``release`` raised:

* left its own tracking entry behind, so the owner still "held" a resource
  its provider had already been asked to take back;
* stopped ``release_all`` at that resource, leaving every later resource the
  owner held unreleased;
* propagated out of ``close()`` --- documented "Never raises", and reachable
  from ``__exit__`` --- before a single provider was closed, so every provider
  stayed open and nothing recorded why.

Owners are also matched exactly. The tracking key joined owner and resource
with ``":"``, and owner ids are built from state names, which may contain one;
recovering the owner by prefix let ``release_all`` of one owner take another
owner's resource out of tracking without returning it.

A failed release is recorded in ``unreleased_resources`` wherever it happens.
In flight it is also raised, and the engine catches and logs it --- so before
the record, a failure inside a run left no trace a caller could check.

Real providers throughout: the subject is what the manager does when a
provider's own ``release`` fails, so the providers are real ones whose
``release`` really does.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from dataknobs_fsm.api.advanced import AdvancedFSM
from dataknobs_fsm.api.simple import SimpleFSM
from dataknobs_fsm.config.builder import FSMBuilder
from dataknobs_fsm.resources.base import ResourceHealth, ResourceMetrics, ResourceStatus
from dataknobs_fsm.resources.manager import ResourceManager

from _trivial_fsm import trivial_config


class _Provider:
    """A provider that records what it hands out, takes back and closes."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.status = ResourceStatus.IDLE
        self.issued = 0
        self.released: list[Any] = []
        self.closed = False

    def acquire(self, **kwargs: object) -> object:
        self.issued += 1
        return f"{self.name}-{self.issued}"

    def release(self, resource: Any) -> None:
        self.released.append(resource)

    def validate(self, resource: Any) -> bool:
        return resource is not None

    def health_check(self) -> ResourceHealth:
        return ResourceHealth.HEALTHY

    def get_metrics(self) -> ResourceMetrics:
        return ResourceMetrics()

    def close(self) -> None:
        self.closed = True


class _ReleaseFails(_Provider):
    """A provider whose release raises, as a connection already gone would."""

    def release(self, resource: Any) -> None:
        raise RuntimeError(f"{self.name}: release failed")


def _manager(**providers: _Provider) -> ResourceManager:
    manager = ResourceManager()
    for name, provider in providers.items():
        manager.register_provider(name, provider)
    return manager


# --------------------------------------------------------------------------- #
# release / release_all --- in flight, the failure propagates
# --------------------------------------------------------------------------- #


def test_a_failed_release_still_drops_its_tracking_entry() -> None:
    """The provider's error reaches the caller, and the owner no longer holds it.

    The provider was asked to take the resource back; whether or not it
    managed to, the manager must not go on handing the same handle to this
    owner or releasing it a second time at teardown.
    """
    manager = _manager(bad=_ReleaseFails("bad"))
    manager.acquire("bad", "owner")

    with pytest.raises(RuntimeError, match="bad: release failed"):
        manager.release("bad", "owner")

    assert not manager.has_resource("bad", "owner")
    assert manager.get_resource_owners("bad") == set()
    assert set(manager.unreleased_resources) == {("owner", "bad")}


def test_release_all_releases_the_rest_and_then_raises_every_failure() -> None:
    """Every resource is attempted; the failures come back together."""
    good = _Provider("good")
    manager = _manager(bad=_ReleaseFails("bad"), good=good, worse=_ReleaseFails("worse"))
    for name in ("bad", "good", "worse"):
        manager.acquire(name, "owner")

    with pytest.raises(ExceptionGroup) as raised:
        manager.release_all("owner")

    failures = sorted(str(error) for error in raised.value.exceptions)
    assert failures == ["bad: release failed", "worse: release failed"]
    assert good.released == ["good-1"], "the healthy resource was not handed back"
    for name in ("bad", "good", "worse"):
        assert not manager.has_resource(name, "owner")
    assert set(manager.unreleased_resources) == {("owner", "bad"), ("owner", "worse")}


def test_release_all_raises_nothing_when_every_release_succeeds() -> None:
    good = _Provider("good")
    manager = _manager(good=good)
    manager.acquire("good", "owner")

    manager.release_all("owner")

    assert good.released == ["good-1"]


def test_release_all_touches_only_its_own_owner() -> None:
    """An owner id containing ``":"`` is not another owner's resource.

    Owner ids embed state names, so ``"o"`` and ``"o:x"`` are both possible.
    The tracking key is ``f"{owner}:{name}"``, so ``"o:x:db"`` starts with
    ``"o:"`` and was read as owner ``"o"`` holding a resource named
    ``"x:db"`` --- which no provider is registered under, so it was dropped
    from tracking and never handed back.
    """
    provider = _Provider("db")
    manager = _manager(db=provider)
    manager.acquire("db", "o")
    manager.acquire("db", "o:x")

    manager.release_all("o")

    assert not manager.has_resource("db", "o")
    assert manager.has_resource("db", "o:x"), "another owner's resource was released"
    assert provider.released == ["db-1"]


def test_an_owner_and_a_resource_name_cannot_collide() -> None:
    """Owner ``"o:x"`` with ``"db"`` and owner ``"o"`` with ``"x:db"`` are two.

    Joined with ``":"`` both are ``"o:x:db"``, so the second acquisition was
    answered with the first one's handle.
    """
    plain, dotted = _Provider("db"), _Provider("x:db")
    manager = _manager(db=plain, **{"x:db": dotted})

    first = manager.acquire("db", "o:x")
    second = manager.acquire("x:db", "o")

    assert (first, second) == ("db-1", "x:db-1")


# --------------------------------------------------------------------------- #
# close / cleanup --- at teardown, the failure is recorded, never raised
# --------------------------------------------------------------------------- #


def _teardown_scene() -> tuple[ResourceManager, _ReleaseFails, _Provider]:
    bad = _ReleaseFails("bad")
    good = _Provider("good")
    manager = _manager(bad=bad, good=good)
    manager.acquire("bad", "owner")
    manager.acquire("good", "owner")
    return manager, bad, good


def test_close_records_a_failed_release_and_still_closes_every_provider() -> None:
    manager, bad, good = _teardown_scene()

    manager.close()

    assert good.released == ["good-1"]
    assert bad.closed and good.closed, "a failed release stopped the providers closing"
    assert set(manager.unreleased_resources) == {("owner", "bad")}
    assert not manager.unclosed_providers, "the provider itself closed cleanly"
    assert manager.get_all_providers() == {}


@pytest.mark.asyncio
async def test_cleanup_records_a_failed_release_and_still_closes_every_provider() -> None:
    manager, bad, good = _teardown_scene()

    await manager.cleanup()

    assert good.released == ["good-1"]
    assert bad.closed and good.closed, "a failed release stopped the providers closing"
    assert set(manager.unreleased_resources) == {("owner", "bad")}
    assert not manager.unclosed_providers, "the provider itself closed cleanly"
    assert manager.get_all_providers() == {}


def test_teardown_releases_each_owner_whatever_its_id_contains() -> None:
    """Teardown hands back the resource of an owner whose id holds a ``":"``."""
    provider = _Provider("db")
    manager = _manager(db=provider)
    manager.acquire("db", "arc_ns:a_to_b_run1")

    manager.close()

    assert provider.released == ["db-1"]
    assert not manager.unreleased_resources


def test_unreleased_resources_is_empty_when_teardown_succeeds() -> None:
    manager = _manager(good=_Provider("good"))
    manager.acquire("good", "owner")

    manager.close()

    assert manager.unreleased_resources == {}


def test_unreleased_resources_survives_a_second_close_and_is_read_only() -> None:
    manager, _, _ = _teardown_scene()

    manager.close()
    manager.close()

    assert set(manager.unreleased_resources) == {("owner", "bad")}, (
        "the second close erased the record"
    )
    with pytest.raises(TypeError):
        manager.unreleased_resources[("x", "y")] = "nonsense"  # type: ignore[index]


# --------------------------------------------------------------------------- #
# The record is readable from the object a caller holds
# --------------------------------------------------------------------------- #


def test_advanced_fsm_reports_a_resource_teardown_could_not_release() -> None:
    """The record is read from the API object, not from its manager.

    Held here by acquiring through the built FSM's public ``resource_manager``
    --- the manager the API object closes --- so that teardown is what meets it.
    """
    core = FSMBuilder().build(trivial_config())
    core.resource_manager.register_provider("bad", _ReleaseFails("bad"))
    core.resource_manager.acquire("bad", "caller")
    fsm = AdvancedFSM(core)

    fsm.close()

    assert set(fsm.unreleased_resources) == {("caller", "bad")}
    assert not fsm.unclosed_providers


def _subflow_config() -> dict[str, Any]:
    """``start`` holds ``bad`` while it pushes into ``sub``; the pop releases it."""
    return {
        "name": "pushing",
        "main_network": "main",
        "resources": [
            {"name": "bad", "type": "custom", "config": {"class": f"{__name__}:_ReleaseFails"}},
        ],
        "networks": [
            {
                "name": "main",
                "states": [
                    {
                        "name": "start",
                        "is_start": True,
                        "resources": ["bad"],
                        "arcs": [
                            {"target": "after", "target_network": "sub", "return_state": "after"}
                        ],
                    },
                    {"name": "after", "arcs": [{"target": "end"}]},
                    {"name": "end", "is_end": True},
                ],
            },
            {
                "name": "sub",
                "states": [
                    {"name": "s1", "is_start": True, "arcs": [{"target": "s2"}]},
                    {"name": "s2", "is_end": True},
                ],
            },
        ],
    }


def test_a_release_that_fails_inside_a_run_is_recorded_and_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The run carries on, the log names the provider's error, the record keeps it.

    The pop releases the pushing state's resources with ``release_all``, whose
    failures arrive as a group. Its own message only counts them, so the
    engine logs each one.
    """
    with caplog.at_level(logging.WARNING, logger="dataknobs_fsm.execution.async_engine"):
        with SimpleFSM(_subflow_config()) as fsm:
            assert fsm.process({"id": 1})["success"]

    assert "bad: release failed" in caplog.text
    assert [name for _, name in fsm.unreleased_resources] == ["bad"]
