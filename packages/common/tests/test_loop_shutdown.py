"""A callback registered on an event loop runs on that loop as it shuts down."""

from __future__ import annotations

import asyncio
import gc
import logging

import pytest

from dataknobs_common.loop_shutdown import at_loop_shutdown


def test_the_callback_runs_on_its_loop_as_the_loop_shuts_down() -> None:
    seen: list[tuple[asyncio.AbstractEventLoop, bool]] = []

    async def note() -> None:
        loop = asyncio.get_running_loop()
        seen.append((loop, loop.is_running()))

    async def register() -> asyncio.AbstractEventLoop:
        await at_loop_shutdown(note)
        assert seen == []
        return asyncio.get_running_loop()

    loop = asyncio.run(register())

    assert seen == [(loop, True)]


def test_each_loop_runs_its_own_callbacks() -> None:
    ran: list[str] = []

    async def register(name: str) -> None:
        async def note() -> None:
            ran.append(name)

        await at_loop_shutdown(note)

    asyncio.run(register("first"))
    assert ran == ["first"]
    asyncio.run(register("second"))
    assert ran == ["first", "second"]


def test_a_cancelled_callback_does_not_run() -> None:
    ran: list[str] = []

    async def note() -> None:
        ran.append("ran")

    async def register_and_cancel() -> None:
        hook = await at_loop_shutdown(note)
        hook.cancel()
        assert hook.cancelled

    asyncio.run(register_and_cancel())

    assert ran == []


def test_a_callback_runs_even_when_nothing_keeps_its_handle() -> None:
    ran: list[str] = []

    async def note() -> None:
        ran.append("ran")

    async def register() -> None:
        await at_loop_shutdown(note)
        gc.collect()
        await asyncio.sleep(0)
        assert ran == [], "the callback ran before its loop shut down"

    asyncio.run(register())

    assert ran == ["ran"]


def test_a_failing_callback_is_logged_and_the_others_still_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ran: list[str] = []

    async def fail() -> None:
        raise ConnectionError("gone")

    async def note() -> None:
        ran.append("ran")

    async def register() -> None:
        await at_loop_shutdown(fail)
        await at_loop_shutdown(note)

    with caplog.at_level(logging.ERROR, logger="dataknobs_common.loop_shutdown"):
        asyncio.run(register())

    assert ran == ["ran"]
    assert "gone" in caplog.text


def test_a_loop_closed_without_shutting_down_runs_nothing() -> None:
    ran: list[str] = []

    async def note() -> None:
        ran.append("ran")

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(at_loop_shutdown(note))
    finally:
        loop.close()
    del loop
    gc.collect()

    async def register_on_another_loop() -> None:
        await at_loop_shutdown(note)

    asyncio.run(register_on_another_loop())

    assert ran == ["ran"]
