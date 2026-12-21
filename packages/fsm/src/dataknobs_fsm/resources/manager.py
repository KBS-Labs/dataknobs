# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Central resource manager for FSM.

Teardown is routed by method name --- see the convention in
:mod:`dataknobs_fsm.resources.base`. This module both enforces it
(:meth:`ResourceManager.register_provider`) and reports where it cannot be
honoured (:attr:`ResourceManager.unclosed_providers`).
"""

import asyncio
import logging
import threading
from contextlib import contextmanager
from types import MappingProxyType, TracebackType
from typing import Any, Dict, Iterator, Mapping, Self, Set

from dataknobs_common import is_async_callable

from dataknobs_fsm.functions.base import ResourceError, ResourceConfig
from dataknobs_fsm.resources.base import (
    AsyncCleanable,
    AsyncClosable,
    IResourceProvider,
    IResourcePool,
    ResourceStatus,
    ResourceHealth,
    ResourceMetrics,
)
from dataknobs_fsm.resources.pool import ResourcePool, PoolConfig
from dataknobs_fsm.resources.factory import (
    ResourceBuildError,
    build_provider,
    resource_entry,
    static_data,
)

logger = logging.getLogger(__name__)

#: Recorded against a provider whose awaited teardown the synchronous path
#: cannot run. The text is diagnostic, not contractual --- assert on the keys
#: of :attr:`ResourceManager.unclosed_providers`, never on these strings.
_SKIPPED_ASYNC_TEARDOWN = (
    "teardown must be awaited (aclose); close() cannot run it, "
    "so the underlying transport is still open"
)


def _check_teardown_convention(name: str, provider: Any) -> None:
    """Refuse a provider whose teardown is spelled against its asyncness.

    Both directions, because the registry routes on the name and so a name
    that lies about the method is the whole defect --- in either direction:

    * an awaited ``close`` is called by the synchronous path, which discards
      the coroutine it returns and reports success;
    * a synchronous ``aclose``/``cleanup`` is *awaited*, which runs the body
      and then raises ``TypeError`` on the ``await``, so a teardown that in
      fact completed is recorded as one that failed --- and on the
      synchronous path it is never called at all.

    Presence is tested as "not ``None``" to match
    :class:`~dataknobs_fsm.resources.base.AsyncClosable` exactly: a class
    disclaiming an inherited hook with ``aclose = None`` fails that
    ``isinstance`` too, so it must not be refused here either.

    Args:
        name: The registration name, for the message.
        provider: The provider about to be registered.

    Raises:
        ValueError: If a teardown method's name contradicts its asyncness.
    """
    if is_async_callable(getattr(provider, "close", None)):
        raise ValueError(
            f"Provider '{name}' defines an async close(). Resource teardown "
            "is synchronous by convention; name an awaitable teardown "
            "'aclose()' so ResourceManager.cleanup() can await it."
        )

    for spelling in ("aclose", "cleanup"):
        teardown = getattr(provider, spelling, None)
        if teardown is not None and not is_async_callable(teardown):
            raise ValueError(
                f"Provider '{name}' defines a synchronous {spelling}(). "
                f"Resource teardown named '{spelling}' is awaited by "
                "convention; name a synchronous teardown 'close()' so "
                "ResourceManager.close() can call it."
            )


class ResourceManager:
    """Manages resources across the FSM system."""

    def __init__(self) -> None:
        """Initialize the resource manager."""
        self._providers: Dict[str, IResourceProvider] = {}
        self._pools: Dict[str, IResourcePool] = {}
        # Keyed by (owner_id, resource_name): a pair, never a joined string, so
        # no owner id or resource name can collide with another's.
        self._resources: Dict[tuple[str, str], Any] = {}
        self._resource_owners: Dict[str, Set[str]] = {}  # resource_name -> owner_ids
        self._lock = threading.RLock()
        self._closed = False
        self._unclosed_providers: Dict[str, str] = {}
        self._unreleased_resources: Dict[tuple[str, str], str] = {}

    @property
    def unclosed_providers(self) -> Mapping[str, str]:
        """Providers whose teardown did not complete, name to reason.

        Empty is the normal answer, and asserting it is how a caller that
        cares about resource lifetime checks that nothing was left open::

            with SimpleFSM(config) as fsm:
                ...
            assert not fsm.unclosed_providers

        Two populations are recorded: a provider whose teardown must be
        awaited but was closed synchronously, and a provider whose teardown
        raised. A provider exposing no teardown at all is *not* recorded ---
        there was nothing to close, which is a legitimate shape.

        Lifetime-scoped and monotonic: entries accumulate and are never
        cleared. :meth:`close` is terminal and empties the registry, so a
        second call finds nothing to close and would otherwise reset the
        record, erasing the first call's evidence.

        The reason strings are diagnostic and may change. Assert on the keys.
        """
        with self._lock:
            return MappingProxyType(dict(self._unclosed_providers))

    def _record_unclosed(self, name: str, reason: str) -> None:
        """Note that ``name``'s teardown did not complete."""
        with self._lock:
            self._unclosed_providers[name] = reason

    @property
    def unreleased_resources(self) -> Mapping[tuple[str, str], str]:
        """Acquired resources a provider failed to take back, to the reason.

        Keyed by ``(owner_id, resource_name)``. Empty is the normal answer.

        Every failed :meth:`release` is recorded, whenever it happens. In
        flight the failure is also raised, and the callers inside a run catch
        and log it, so the record is the one place it is kept. At teardown it
        is recorded and *not* raised: :meth:`close` and :meth:`cleanup` release
        every resource still held before closing the providers that issued
        them, a failure there does not stop the rest, and neither method may
        raise --- both are reachable from ``__exit__`` / ``__aexit__``.

        A resource from a pooled provider (registered with a ``pool_config``)
        is returned to its pool, and while the pool is open it handles its
        provider's failure to release one itself --- logged and counted in the
        pool's metrics --- so it is not recorded here.

        Kept apart from :attr:`unclosed_providers` because the two are
        independent: a provider can close cleanly after failing to take one
        resource back, and a resource can be released by a provider whose own
        close later fails.

        Lifetime-scoped and monotonic, like :attr:`unclosed_providers`. The
        reason strings are diagnostic and may change; assert on the keys.
        """
        with self._lock:
            return MappingProxyType(dict(self._unreleased_resources))

    def register_provider(
        self, name: str, provider: IResourceProvider, pool_config: PoolConfig | None = None
    ) -> None:
        """Register a resource provider.

        Args:
            name: Resource name.
            provider: Resource provider.
            pool_config: Optional pool configuration.

        Raises:
            ResourceError: If the manager is closed or closing. Reported the
                way :meth:`acquire` reports the same condition, so a caller
                asking "did I use this after tearing it down?" catches one
                type rather than two.
            ValueError: If ``name`` is taken, or if a teardown method's name
                contradicts its asyncness --- an awaited ``close``, or a
                synchronous ``aclose``/``cleanup`` (see the teardown
                convention in :mod:`dataknobs_fsm.resources.base`).
        """
        # Before the convention check, because a closed manager is closed
        # whatever the provider looks like: running the shape check first
        # would report a misnamed teardown to a caller whose real mistake is
        # the sequencing, and they would fix the name and hit this anyway.
        #
        # `close` and `cleanup` both claim closure before they begin, so this
        # covers teardown in progress as well as teardown finished. That is
        # the case it exists for: a provider registered during the awaited
        # sweep is in neither the classification pass nor the final clear, so
        # it was never closed, never recorded in `unclosed_providers`, and
        # gone from the registry -- an open transport with nothing naming it.
        if self._closed:
            raise ResourceError(
                "Resource manager is closed",
                resource_name=name,
                operation="register_provider",
            )

        # Every provider enters here --- `register_from_dict` and the config
        # builder both end at this call --- so it is the one place the teardown
        # convention can be enforced for providers this package never sees.
        # Raising rather than warning: a provider whose teardown is misnamed
        # cannot be torn down correctly by any caller of this manager, and this
        # is the last moment its author can still act on the mistake.
        _check_teardown_convention(name, provider)

        with self._lock:
            if name in self._providers:
                raise ValueError(f"Provider '{name}' already registered")

            self._providers[name] = provider

            if pool_config:
                # Create a pool for this provider
                pool = ResourcePool(provider, pool_config)
                self._pools[name] = pool

    def unregister_provider(self, name: str) -> None:
        """Unregister a resource provider.

        Args:
            name: Resource name.
        """
        with self._lock:
            # Close pool if exists
            if name in self._pools:
                self._pools[name].close()
                del self._pools[name]

            # Remove provider
            if name in self._providers:
                provider = self._providers[name]
                if hasattr(provider, "close"):
                    provider.close()
                del self._providers[name]

    def get_provider(self, name: str) -> IResourceProvider | None:
        """Get a resource provider by name.

        Args:
            name: Resource name.

        Returns:
            The resource provider or None if not found.
        """
        with self._lock:
            return self._providers.get(name)

    def get_all_providers(self) -> Dict[str, IResourceProvider]:
        """Get all registered resource providers.

        Returns:
            Dictionary of resource name to provider.
        """
        with self._lock:
            return dict(self._providers)

    def acquire(self, name: str, owner_id: str, timeout: float | None = None, **kwargs: Any) -> Any:
        """Acquire a resource.

        Args:
            name: Resource name.
            owner_id: ID of the owner (e.g., state instance ID).
            timeout: Acquisition timeout.
            **kwargs: Additional provider-specific parameters.

        Returns:
            The acquired resource.

        Raises:
            ResourceError: If acquisition fails.
        """
        if self._closed:
            raise ResourceError(
                "Resource manager is closed", resource_name=name, operation="acquire"
            )

        # First check if provider exists and if owner already has resource
        with self._lock:
            if name not in self._providers:
                raise ResourceError(
                    f"Unknown resource '{name}'", resource_name=name, operation="acquire"
                )

            # Check if owner already has this resource
            owner_key = (owner_id, name)
            if owner_key in self._resources:
                return self._resources[owner_key]

            # Check if we have a pool for this resource
            has_pool = name in self._pools

        # Acquire resource outside of lock to prevent deadlock
        if has_pool:
            resource = self._pools[name].acquire(timeout)
        else:
            resource = self._providers[name].acquire(**kwargs)

        # Re-acquire lock to track ownership
        with self._lock:
            # Double-check that owner doesn't have resource (race condition check)
            owner_key = (owner_id, name)
            if owner_key in self._resources:
                # Another thread already acquired for this owner, release the extra
                if has_pool:
                    self._pools[name].release(resource)
                else:
                    self._providers[name].release(resource)
                return self._resources[owner_key]

            # Track ownership
            self._resources[owner_key] = resource
            if name not in self._resource_owners:
                self._resource_owners[name] = set()
            self._resource_owners[name].add(owner_id)

            return resource

    def release(self, name: str, owner_id: str) -> None:
        """Release a resource.

        The owner stops holding the resource whether or not its provider
        takes it back: the tracking entry is dropped before the provider is
        asked, so a failed release cannot leave the owner "holding" a handle
        its provider was already told to reclaim --- which :meth:`acquire`
        would then hand out again, and teardown would release a second time.
        A failure is recorded in :attr:`unreleased_resources`, then raised.

        Args:
            name: Resource name.
            owner_id: ID of the owner.

        Raises:
            Exception: Whatever the pool's or provider's ``release`` raised,
                unchanged.
        """
        with self._lock:
            owner_key = (owner_id, name)

            if owner_key not in self._resources:
                return  # Resource not acquired or already released

            resource = self._resources.pop(owner_key)
            if name in self._resource_owners:
                self._resource_owners[name].discard(owner_id)

            try:
                if name in self._pools:
                    self._pools[name].release(resource)
                elif name in self._providers:
                    self._providers[name].release(resource)
            except Exception as e:
                self._unreleased_resources[owner_key] = f"release() raised: {e}"
                raise

    def _owned_resource_names(self, owner_id: str) -> list[str]:
        """Names of the resources ``owner_id`` holds.

        Read from ``_resource_owners``, which maps each name to its owners,
        so an owner is matched exactly. Owner ids are built from state names,
        which may contain ``":"``; matching them by prefix would claim the
        resources of every owner whose id extends this one.
        """
        with self._lock:
            return [name for name, owners in self._resource_owners.items() if owner_id in owners]

    def release_all(self, owner_id: str) -> None:
        """Release all resources owned by an owner.

        Every resource is attempted: one whose release fails does not stop
        the rest from being handed back.

        Args:
            owner_id: ID of the owner.

        Raises:
            ExceptionGroup: If any release failed, holding every failure, each
                with a note naming the resource. Raised after all of them have
                been attempted, and every one of them has left tracking.
        """
        failures: list[Exception] = []
        with self._lock:
            for resource_name in self._owned_resource_names(owner_id):
                try:
                    self.release(resource_name, owner_id)
                except Exception as e:
                    e.add_note(f"releasing resource {resource_name!r} for owner {owner_id!r}")
                    failures.append(e)
        if failures:
            raise ExceptionGroup(
                f"{len(failures)} resource(s) held by {owner_id!r} failed to release",
                failures,
            )

    def get_resource(self, name: str, owner_id: str) -> Any | None:
        """Get an acquired resource.

        Args:
            name: Resource name.
            owner_id: ID of the owner.

        Returns:
            The resource if acquired, None otherwise.
        """
        owner_key = (owner_id, name)
        return self._resources.get(owner_key)

    def has_resource(self, name: str, owner_id: str) -> bool:
        """Check if an owner has acquired a resource.

        Args:
            name: Resource name.
            owner_id: ID of the owner.

        Returns:
            True if the owner has the resource.
        """
        owner_key = (owner_id, name)
        return owner_key in self._resources

    def validate_resource(self, name: str) -> bool:
        """Validate a resource provider.

        Args:
            name: Resource name.

        Returns:
            True if the resource is valid.
        """
        with self._lock:
            if name not in self._providers:
                return False

            # Create a test resource to validate
            try:
                resource = self._providers[name].acquire()
                valid = self._providers[name].validate(resource)
                self._providers[name].release(resource)
                return valid
            except Exception:
                return False

    def health_check(self, name: str | None = None) -> Dict[str, ResourceHealth]:
        """Check health of resources.

        Args:
            name: Optional specific resource name.

        Returns:
            Health status by resource name.
        """
        with self._lock:
            if name:
                if name in self._providers:
                    return {name: self._providers[name].health_check()}
                else:
                    return {name: ResourceHealth.UNKNOWN}

            # Check all resources
            health_status = {}
            for resource_name, provider in self._providers.items():
                try:
                    health_status[resource_name] = provider.health_check()
                except Exception:
                    health_status[resource_name] = ResourceHealth.UNKNOWN

            return health_status

    def get_metrics(self, name: str | None = None) -> Dict[str, ResourceMetrics]:
        """Get resource metrics.

        Args:
            name: Optional specific resource name.

        Returns:
            Metrics by resource name.
        """
        with self._lock:
            if name:
                metrics = {}
                if name in self._providers:
                    metrics[name] = self._providers[name].get_metrics()
                if name in self._pools:
                    metrics[f"{name}_pool"] = self._pools[name].get_metrics()
                return metrics

            # Get all metrics
            all_metrics = {}
            for resource_name, provider in self._providers.items():
                all_metrics[resource_name] = provider.get_metrics()
            for resource_name, pool in self._pools.items():
                all_metrics[f"{resource_name}_pool"] = pool.get_metrics()

            return all_metrics

    @contextmanager
    def resource_context(
        self, name: str, owner_id: str, timeout: float | None = None, **kwargs: Any
    ) -> Iterator[Any]:
        """Context manager for resource acquisition.

        Args:
            name: Resource name.
            owner_id: ID of the owner.
            timeout: Acquisition timeout.
            **kwargs: Additional parameters.

        Yields:
            The acquired resource.
        """
        resource = self.acquire(name, owner_id, timeout, **kwargs)
        try:
            yield resource
        finally:
            self.release(name, owner_id)

    def configure_from_requirements(
        self, requirements: list[ResourceConfig], owner_id: str
    ) -> Dict[str, Any]:
        """Configure resources from requirements.

        Args:
            requirements: List of resource configurations.
            owner_id: ID of the owner.

        Returns:
            Dictionary of acquired resources.

        Raises:
            ResourceError: If any resource cannot be acquired.
        """
        acquired = {}

        try:
            for config in requirements:
                resource = self.acquire(config.name, owner_id, timeout=config.timeout)
                acquired[config.name] = resource

            return acquired

        except Exception as e:
            # Release any acquired resources on failure
            for name in acquired:
                try:
                    self.release(name, owner_id)
                except Exception:
                    pass
            raise ResourceError(
                f"Failed to acquire resources ({type(e).__name__})",
                resource_name="multiple",
                operation="configure",
            ) from e

    def _release_acquired_and_close_pools(self) -> None:
        """Return every acquired resource and close every pool.

        Shared by :meth:`close` and :meth:`cleanup` so the two halves of the
        lifecycle cannot drift. They already had: the async half cleared
        ``_pools`` without closing the pools, so a pool's resources were
        never handed back to their provider and its connections stayed open
        until garbage collection — while the sync half released them
        correctly.

        Ordering is load-bearing: resources are released *before* providers
        are closed, since releasing hands them back to the provider that
        issued them.

        Each release is isolated, as each provider's close is: one that
        raises is recorded in :attr:`unreleased_resources` (by :meth:`release`)
        and the sweep goes on, so the rest are still released, the pools still
        closed, and the caller still reaches the providers.
        """
        with self._lock:
            held = [
                (owner_id, name)
                for name, owners in self._resource_owners.items()
                for owner_id in owners
            ]
            for owner_id, name in held:
                try:
                    self.release(name, owner_id)
                except Exception as e:
                    # Already recorded by `release`; logged here, not raised.
                    logger.error("Error releasing %s held by %s: %s", name, owner_id, e)

            # Close all pools
            for pool in self._pools.values():
                pool.close()
            self._pools.clear()

    def close(self) -> None:
        """Close the resource manager and release all resources.

        Terminal: a closed manager rejects further :meth:`acquire` calls.
        Use :meth:`cleanup` from async code — it does everything this does
        and additionally awaits providers whose cleanup is a coroutine.

        Never raises: a resource whose release fails is recorded in
        :attr:`unreleased_resources`, a provider that fails teardown in
        :attr:`unclosed_providers`, and the rest are still released and
        closed. This method is reachable from ``__exit__``, where propagating
        would replace whatever the ``with`` body was raising.
        """
        self._closed = True
        self._release_acquired_and_close_pools()

        with self._lock:
            # Close all providers. Per-provider isolation matches `cleanup`:
            # without it one raising provider abandons every provider after it
            # in iteration order and skips the registry clear below, leaving a
            # manager marked closed while still holding everything it failed to
            # close. `close` is reachable from `__exit__`, where propagating
            # would additionally replace whatever the `with` body was raising --
            # so the failure is recorded instead of thrown.
            for name, provider in self._providers.items():
                self._close_provider(name, provider)
            self._providers.clear()

            self._resources.clear()
            self._resource_owners.clear()

    async def cleanup(self) -> None:
        """Async cleanup of all resource providers.

        This method performs async cleanup of resources that support it,
        while falling back to sync cleanup for those that don't.

        A strict superset of :meth:`close`: it releases the same acquired
        resources, closes the same pools, and leaves the manager equally
        closed — then additionally awaits providers exposing an ``aclose`` /
        ``cleanup`` coroutine. That is what makes "prefer ``aclose()`` from
        async code" safe advice; while this skipped the release, the pool
        close, and the closed flag, the async form was in some ways the
        *weaker* one, and the two even reported a later ``acquire`` failure
        with different messages for the same underlying state.
        """
        # Claim closure up front exactly as `close` does, so the terminal
        # state does not depend on which half the caller reached for.
        self._closed = True

        # Off the event loop: releasing resources and closing pools calls
        # into provider code that may block.
        await asyncio.to_thread(self._release_acquired_and_close_pools)

        # Names are carried alongside the coroutines: `gather` returns results
        # positionally, so without the pairing a failure can only be reported
        # as an index into a list the reader cannot see.
        awaited: list[tuple[str, Any]] = []
        sync_providers: list[tuple[str, IResourceProvider]] = []

        # Snapshot under the lock, then classify outside it. `close` iterates
        # the registry *under* the lock; this half read it unlocked, so the
        # two disagreed about the same dict and a concurrent
        # `unregister_provider` could abort the sweep mid-way -- leaving every
        # provider after the mutation point untorn-down and the registry
        # uncleared, with the exception surfacing from whatever `aclose` the
        # caller wrote inside `__aexit__`.
        #
        # A snapshot rather than a wider critical section: `self._lock` is a
        # `threading.RLock`, which is re-entrant per *thread* and not per
        # task, so holding it across the `gather` below would block every
        # other thread for the whole of teardown -- and would not make the
        # await points any safer, since the lock is not what a suspended
        # coroutine yields.
        with self._lock:
            registered = list(self._providers.items())

        # Separate async and sync providers
        for name, provider in registered:
            if isinstance(provider, AsyncClosable):
                awaited.append((name, self._async_close_provider(name, provider)))
            elif isinstance(provider, AsyncCleanable):
                awaited.append((name, self._async_cleanup_provider(name, provider)))
            else:
                # Provider only has sync cleanup
                sync_providers.append((name, provider))

        # Run async cleanups concurrently
        if awaited:
            results = await asyncio.gather(*(task for _, task in awaited), return_exceptions=True)
            for (name, _), result in zip(awaited, results, strict=True):
                if isinstance(result, BaseException):
                    logger.error("Error during async cleanup of %s: %s", name, result)
                    self._record_unclosed(name, f"aclose() raised: {result}")

        # Run sync cleanups in executor to avoid blocking
        if sync_providers:
            loop = asyncio.get_running_loop()
            for name, provider in sync_providers:
                try:
                    await loop.run_in_executor(None, self._close_provider, name, provider)
                except Exception as e:
                    logger.error("Error closing sync provider %s: %s", name, e)
                    self._record_unclosed(name, f"close() raised: {e}")

        # Clear tracking data
        with self._lock:
            self._resources.clear()
            self._resource_owners.clear()
            self._pools.clear()
            self._providers.clear()

    async def _async_close_provider(self, name: str, provider: AsyncClosable) -> None:
        """Close a provider whose teardown must be awaited.

        Args:
            name: Provider name
            provider: Provider instance
        """
        try:
            await provider.aclose()
            logger.debug("Successfully closed async provider %s", name)
        except Exception as e:
            logger.error("Error closing async provider %s: %s", name, e)
            raise

    async def _async_cleanup_provider(self, name: str, provider: AsyncCleanable) -> None:
        """Clean up a provider spelling its awaited teardown ``cleanup``.

        Args:
            name: Provider name
            provider: Provider instance
        """
        try:
            await provider.cleanup()
            logger.debug("Successfully cleaned up async provider %s", name)
        except Exception as e:
            logger.error("Error cleaning up async provider %s: %s", name, e)
            raise

    def _close_provider(self, name: str, provider: IResourceProvider) -> None:
        """Close a provider synchronously, recording what it could not finish.

        Two things can go wrong here and neither may propagate --- this runs
        from :meth:`close`, which is reachable from ``__exit__`` --- so both
        are recorded in :attr:`unclosed_providers` instead.

        The provider's awaited teardown cannot be run from here: there is no
        loop to await it on, and starting one is not available to a method
        ``__exit__`` may call while a loop is already running in this thread.
        Its synchronous ``close`` still runs (on a
        :class:`~dataknobs_fsm.resources.base.BaseResourceProvider` that
        releases the acquired handles), and what it could not do is reported
        rather than logged as a success.

        Args:
            name: Provider name
            provider: Provider instance
        """
        needs_await = isinstance(provider, (AsyncClosable, AsyncCleanable))
        close = getattr(provider, "close", None)

        if close is not None:
            try:
                close()
            except Exception as e:
                logger.error("Error closing provider %s: %s", name, e)
                self._record_unclosed(name, f"close() raised: {e}")
                return

        if needs_await:
            logger.error(
                "Provider %s was closed synchronously; its awaited teardown was "
                "NOT run and the underlying transport is still open. Use "
                "`await ResourceManager.cleanup()`, or close the FSM with "
                "`await aclose()` / `async with`.",
                name,
            )
            self._record_unclosed(name, _SKIPPED_ASYNC_TEARDOWN)
        elif close is not None:
            logger.debug("Successfully closed sync provider %s", name)

    def create_provider_from_dict(self, name: str, config: Dict[str, Any]) -> IResourceProvider:
        """Create a resource provider from a dictionary configuration.

        A dict with a ``type`` is one entry of a configuration file's
        ``resources:`` without its ``name`` ---
        ``{"type": "filesystem", "config": {"base_path": "/data"}}`` --- checked
        by the same model and built by the same function
        (:func:`~dataknobs_fsm.resources.factory.build_provider`), so it gets
        the provider a configuration file declaring it would.

        A dict without one is static data: ``{"data": {...}}`` makes a
        provider that hands out that value. ``data`` is its only key.

        Either may carry a ``name``, as a configuration file's entry does, if
        it is the one the resource is registered under.

        Args:
            name: Resource name
            config: Dictionary configuration for the resource

        Returns:
            Resource provider instance

        Raises:
            ValueError: Naming the resource, if a typed dict is not a valid
                resource entry (an unknown or upper-case ``type``, provider
                parameters beside ``type`` rather than under ``config``), if
                its provider cannot be built --- a type with no provider here,
                a ``custom`` class that is missing, unimportable or not a
                provider, or a constructor that refuses its ``config`` (the
                original error is the ``__cause__``) --- if an untyped dict
                carries a key other than ``data``, or if either names another
                resource.
            TypeError: Naming the resource, if ``config`` is not a dict.
        """
        if not isinstance(config, Mapping):
            raise TypeError(
                f"Resource {name!r} must be configured by a dict, not "
                f"{type(config).__name__}; register a provider instance with "
                "register_provider()"
            )
        if "type" in config:
            entry = resource_entry(name, config)
            try:
                return build_provider(entry)
            except ResourceBuildError:
                raise  # Already names the resource, and has no other cause.
            except Exception as error:
                raise ValueError(f"Resource {name!r} could not be built: {error}") from error
        data = static_data(name, config)

        # Create a simple in-memory resource provider
        class SimpleResourceProvider(IResourceProvider):
            """Simple in-memory resource provider for testing and basic use cases.

            Provides a lightweight resource provider that stores data in memory
            from configuration. Useful for testing FSMs without external dependencies
            or for simple static data resources.
            """

            def __init__(self, name: str, config: Dict[str, Any]) -> None:
                self.name = name
                self.config = config
                self.data = config.get("data", {})
                self._status = ResourceStatus.IDLE

            def acquire(self, **kwargs: Any) -> Any:
                self._status = ResourceStatus.BUSY
                return self.data

            def release(self, resource: Any) -> None:
                self._status = ResourceStatus.IDLE

            def validate(self, resource: Any) -> bool:
                return resource is not None

            def health_check(self) -> ResourceHealth:
                return ResourceHealth.HEALTHY

            def get_metrics(self) -> ResourceMetrics:
                return ResourceMetrics(
                    total_acquisitions=0,
                    active_connections=1 if self._status == ResourceStatus.BUSY else 0,
                    failed_acquisitions=0,
                )

            async def get_resource(self) -> Any:
                return self.data

            def close(self) -> None:
                """Nothing to release: the data is a dict from the config."""

        return SimpleResourceProvider(name, {"data": data})

    def create_simple_provider(self, name: str, data: Any) -> IResourceProvider:
        """Create a simple resource provider with static data.

        Args:
            name: Resource name
            data: The resource data to provide

        Returns:
            Resource provider instance
        """
        return self.create_provider_from_dict(name, {"data": data})

    def register_from_dict(self, name: str, config: Dict[str, Any]) -> None:
        """Register a resource provider from a dictionary configuration.

        Args:
            name: Resource name
            config: Dictionary configuration for the resource
        """
        provider = self.create_provider_from_dict(name, config)
        self.register_provider(name, provider)

    def __enter__(self) -> Self:
        """Enter context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit context manager."""
        self.close()

    def get_resource_status(self, name: str) -> Dict[str, Any]:
        """Get status information for a resource.

        Args:
            name: Resource name.

        Returns:
            Status dictionary with provider and pool information.
        """
        with self._lock:
            status = {
                "provider_exists": name in self._providers,
                "has_pool": name in self._pools,
                "active_count": 0,
                "owners": list(self._resource_owners.get(name, set())),
            }

            if name in self._providers:
                try:
                    metrics = self._providers[name].get_metrics()
                    status["active_count"] = metrics.active_connections
                    status["total_acquires"] = metrics.total_acquisitions
                    status["total_releases"] = (
                        metrics.total_acquisitions - metrics.active_connections
                    )
                except Exception:
                    pass

            return status

    def get_all_resources(self) -> Dict[str, Dict[str, Any]]:
        """Get information about all registered resources.

        Returns:
            Dictionary mapping resource names to their status.
        """
        with self._lock:
            all_resources = {}
            for name in self._providers:
                all_resources[name] = self.get_resource_status(name)
            return all_resources

    def get_resource_owners(self, name: str) -> Set[str]:
        """Get all owners of a specific resource.

        Args:
            name: Resource name.

        Returns:
            Set of owner IDs.
        """
        with self._lock:
            return self._resource_owners.get(name, set()).copy()
