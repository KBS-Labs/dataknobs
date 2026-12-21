# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Run a coroutine on an event loop as that loop shuts down.

A connection belongs to the event loop it was opened on, and only that loop
can close it. Something that keeps connections per loop, so that one object
can serve a loop and then another (each ``asyncio.run()`` call makes a new
one), therefore has to close a loop's connections before the loop ends. Once
the loop is closed they can only be dropped, unclosed.

asyncio gives no callback for "this loop is ending", but it does close every
asynchronous generator still open on a loop as it shuts down, with the loop
still running: ``asyncio.run()``, ``asyncio.Runner`` and pytest-asyncio all
call ``loop.shutdown_asyncgens()`` before closing their loop.
:func:`at_loop_shutdown` registers one such generator, whose cleanup awaits
the callback::

    hook = await at_loop_shutdown(close_this_loops_connections)
    ...
    hook.cancel()  # closed some other way first

A loop closed without that step (``loop.close()`` called directly) runs no
callback, since there is no running loop left to run it on.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import AsyncGenerator, Awaitable, Callable

logger = logging.getLogger(__name__)

__all__ = ["LoopShutdownHook", "at_loop_shutdown"]

# The hooks waiting on each loop. A loop tracks its generators only weakly,
# so these references are what keep a hook alive until its loop ends.
_waiting: dict[asyncio.AbstractEventLoop, set[LoopShutdownHook]] = {}
_waiting_lock = threading.Lock()


class LoopShutdownHook:
    """A callback waiting for its event loop to shut down.

    Made by :func:`at_loop_shutdown`. Nothing has to keep it: the callback
    runs whether or not the handle is kept, unless it is cancelled.

    Until then it keeps its loop and its callback alive, and with them
    whatever the callback refers to. A hook on a loop closed without shutting
    down is let go by :meth:`cancel`, or by the next :func:`at_loop_shutdown`
    call on any loop.
    """

    def __init__(
        self, loop: asyncio.AbstractEventLoop, callback: Callable[[], Awaitable[object]]
    ) -> None:
        self._loop = loop
        self._callback: Callable[[], Awaitable[object]] | None = callback
        self._cancelled = False
        self._generator: AsyncGenerator[None, None] | None = None

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        """The loop whose shutdown runs the callback."""
        return self._loop

    @property
    def cancelled(self) -> bool:
        """Whether :meth:`cancel` was called before the callback ran."""
        return self._cancelled

    def cancel(self) -> None:
        """Do not run the callback. Safe from any thread, and more than once."""
        if self._callback is not None:
            self._cancelled = True
        self._callback = None
        self._forget()
        # Dropped, the generator is finalized on its own loop (or quietly,
        # if that loop is closed), and finds no callback to run.
        self._generator = None

    def _forget(self) -> None:
        with _waiting_lock:
            hooks = _waiting.get(self._loop)
            if hooks is not None:
                hooks.discard(self)
                if not hooks:
                    del _waiting[self._loop]

    async def _wait(self) -> AsyncGenerator[None, None]:
        try:
            yield
        finally:
            self._forget()
            callback, self._callback = self._callback, None
            if callback is not None:
                try:
                    await callback()
                except Exception:
                    logger.exception(
                        "A callback run as its event loop shut down failed: %r", callback
                    )


async def at_loop_shutdown(callback: Callable[[], Awaitable[object]]) -> LoopShutdownHook:
    """Run ``callback`` on the running loop as that loop shuts down.

    The callback is awaited while the loop is still running, during
    ``loop.shutdown_asyncgens()``, after the loop's remaining tasks have been
    cancelled. An exception it raises is logged. The loop closes all its
    asynchronous generators together, so the callback runs alongside the
    cleanup of any other generator still open on it, in no set order.

    Args:
        callback: Called with no arguments; what it returns is awaited.

    Returns:
        The hook, whose :meth:`~LoopShutdownHook.cancel` stops the callback
        from running.
    """
    loop = asyncio.get_running_loop()
    hook = LoopShutdownHook(loop, callback)
    with _waiting_lock:
        # A loop closed without shutting down never finalizes its hooks.
        for closed in [other for other in _waiting if other.is_closed()]:
            del _waiting[closed]
        _waiting.setdefault(loop, set()).add(hook)
    hook._generator = hook._wait()
    # The first step registers the generator with the running loop.
    await hook._generator.asend(None)
    return hook
