"""Both HTTP providers, against a real local server, asked the same questions.

``SyncHTTPProvider`` and ``AsyncHTTPProvider`` are twins: one interface, one
endpoint, the same answers expected. They were written as two copies and the
copies had drifted --- each defect pinned here was in one of them, or in both
in the same way, and ``AsyncHTTPProvider`` had no tests at all.

Each test runs once per twin through :class:`_Twin`, which presents both as
the same synchronous calls. The async side is driven on one
:class:`asyncio.Runner` for the life of the provider, so its session lives on
one loop as it would in an application. ``scripted_http_server`` is a real
HTTP server, so every request goes through ``requests`` or ``aiohttp``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest

from dataknobs_common.testing import ScriptedHTTPServer, assert_twin_types_agree
from dataknobs_fsm.io.adapters import AsyncHTTPProvider, SyncHTTPProvider
from dataknobs_fsm.io.base import IOConfig, IOMode


class _Twin:
    """One provider, either flavour, behind the same synchronous calls."""

    def __init__(self, flavour: str, config: IOConfig) -> None:
        self.flavour = flavour
        self._runner = asyncio.Runner() if flavour == "async" else None
        self.provider: Any = (
            AsyncHTTPProvider(config) if flavour == "async" else SyncHTTPProvider(config)
        )

    def _run(self, call: Callable[[], Any]) -> Any:
        if self._runner is None:
            return call()
        return self._runner.run(call())

    def open(self) -> None:
        self._run(self.provider.open)

    def close(self) -> None:
        self._run(self.provider.close)

    def read(self, **kwargs: Any) -> Any:
        return self._run(lambda: self.provider.read(**kwargs))

    def write(self, data: Any, **kwargs: Any) -> None:
        self._run(lambda: self.provider.write(data, **kwargs))

    def stream_read(self) -> list[Any]:
        if self._runner is None:
            return list(self.provider.stream_read())

        async def drain() -> list[Any]:
            return [item async for item in self.provider.stream_read()]

        return self._runner.run(drain())

    def batch_read(self, **kwargs: Any) -> list[list[Any]]:
        if self._runner is None:
            return list(self.provider.batch_read(**kwargs))

        async def drain() -> list[list[Any]]:
            return [batch async for batch in self.provider.batch_read(**kwargs)]

        return self._runner.run(drain())

    def batch_write(self, batches: list[list[Any]]) -> None:
        if self._runner is None:
            self.provider.batch_write(iter(batches))
            return

        async def feed() -> AsyncIterator[list[Any]]:
            for batch in batches:
                yield batch

        self._runner.run(self.provider.batch_write(feed()))

    def shut(self) -> None:
        try:
            self.close()
        finally:
            if self._runner is not None:
                self._runner.close()


@pytest.fixture(params=["sync", "async"])
def make_twin(request: pytest.FixtureRequest, scripted_http_server: ScriptedHTTPServer):
    """Build a provider of the parametrised flavour against the local server."""
    made: list[_Twin] = []

    def make(**config: Any) -> _Twin:
        config.setdefault("timeout", 5)
        twin = _Twin(
            request.param,
            IOConfig(
                mode=IOMode.READ, format="json", source=scripted_http_server.url + "/", **config
            ),
        )
        made.append(twin)
        return twin

    yield make
    for twin in made:
        twin.shut()


# --------------------------------------------------------------------------- #
# write: a JSON body is sent as JSON
# --------------------------------------------------------------------------- #


def test_a_record_is_posted_as_json(make_twin, scripted_http_server) -> None:
    """The body was JSON and no request said so: no type, or ``text/plain``."""
    scripted_http_server.answer("POST", "/", json={})
    twin = make_twin()

    twin.write({"id": 1, "name": "a"})

    request = scripted_http_server.last
    assert request.headers["Content-Type"] == "application/json"
    assert request.json() == {"id": 1, "name": "a"}


def test_a_callers_content_type_wins(make_twin, scripted_http_server) -> None:
    scripted_http_server.answer("POST", "/", json={})
    twin = make_twin()

    twin.write({"id": 1}, headers={"Content-Type": "application/vnd.acme+json"})

    assert scripted_http_server.last.headers["Content-Type"] == "application/vnd.acme+json"
    assert scripted_http_server.last.json() == {"id": 1}


def test_a_configured_content_type_wins(make_twin, scripted_http_server) -> None:
    scripted_http_server.answer("POST", "/", json={})
    twin = make_twin(headers={"Content-Type": "application/vnd.acme+json"})

    twin.write({"id": 1})

    assert scripted_http_server.last.headers["Content-Type"] == "application/vnd.acme+json"


def test_text_is_posted_as_given(make_twin, scripted_http_server) -> None:
    """Text is not JSON-encoded a second time, and is not labelled JSON."""
    scripted_http_server.answer("POST", "/", json={})
    twin = make_twin()

    twin.write("plain words")

    assert scripted_http_server.last.body == b"plain words"
    assert "json" not in scripted_http_server.last.headers.get("Content-Type", "")


@pytest.mark.parametrize(
    ("record", "sent"),
    [(None, b"null"), ({"score": float("nan")}, b'{"score": NaN}')],
    ids=["null", "nan"],
)
def test_both_twins_send_the_same_json(make_twin, scripted_http_server, record, sent) -> None:
    """One serialiser for both, so the libraries' own differences do not leak.

    Handed to each library's ``json=``, ``None`` meant no body at all and
    ``requests`` refused ``NaN`` where ``aiohttp`` sent it.
    """
    scripted_http_server.answer("POST", "/", json={})
    twin = make_twin()

    twin.write(record)

    assert scripted_http_server.last.body == sent
    assert scripted_http_server.last.headers["Content-Type"] == "application/json"


def test_a_record_json_cannot_hold_is_refused_alike(make_twin, scripted_http_server) -> None:
    scripted_http_server.answer("POST", "/", json={})
    twin = make_twin()

    with pytest.raises(TypeError):
        twin.write({"when": object()})
    assert scripted_http_server.requests == []


def test_a_batch_is_posted_as_one_json_array(make_twin, scripted_http_server) -> None:
    scripted_http_server.answer("POST", "/", json={})
    twin = make_twin()

    twin.batch_write([[{"id": 1}, {"id": 2}], [{"id": 3}]])

    posts = scripted_http_server.requests_to("/", method="POST")
    assert [p.json() for p in posts] == [[{"id": 1}, {"id": 2}], [{"id": 3}]]
    assert {p.headers["Content-Type"] for p in posts} == {"application/json"}


# --------------------------------------------------------------------------- #
# read and batch_read
# --------------------------------------------------------------------------- #


def test_read_returns_json_or_text_by_content_type(make_twin, scripted_http_server) -> None:
    twin = make_twin()

    scripted_http_server.answer("GET", "/", json={"a": 1}, times=1)
    assert twin.read() == {"a": 1}

    scripted_http_server.answer("GET", "/", body="hello", headers={"Content-Type": "text/plain"})
    assert twin.read() == "hello"


def test_batch_read_pages_until_an_empty_page(make_twin, scripted_http_server) -> None:
    for page in ([{"n": 1}, {"n": 2}], [{"n": 3}], []):
        scripted_http_server.answer("GET", "/", json=page, times=1)
    twin = make_twin()

    assert twin.batch_read(batch_size=2, params={"q": "x"}) == [
        [{"n": 1}, {"n": 2}],
        [{"n": 3}],
    ]
    assert [r.query for r in scripted_http_server.requests] == [
        {"q": ["x"], "page": [str(page)], "limit": ["2"]} for page in range(3)
    ]


def test_batch_read_leaves_the_callers_params_alone(make_twin, scripted_http_server) -> None:
    """The page and limit went into the caller's dict, and stayed there.

    So the next request made with the same dict asked for a page it never
    meant to.
    """
    scripted_http_server.answer("GET", "*", json=[])
    twin = make_twin()
    params = {"q": "x"}

    twin.batch_read(batch_size=2, params=params)
    twin.read(params=params)

    assert params == {"q": "x"}
    assert scripted_http_server.last.query == {"q": ["x"]}


# --------------------------------------------------------------------------- #
# stream_read: one reading of a line-delimited stream
# --------------------------------------------------------------------------- #


def test_stream_read_skips_blank_lines_and_passes_text_through(
    make_twin, scripted_http_server
) -> None:
    """NDJSON with a keep-alive blank line and a line that is not JSON.

    The async twin decoded every line as JSON, newline and all, so the blank
    line raised; the sync twin skipped an empty line and yielded the text line
    as text. Both now read the stream that way, and a line of only whitespace
    counts as blank.
    """
    scripted_http_server.answer(
        "GET", "/", chunks=['{"a": 1}\n', "\n", "not json\n", '{"a": 2}\r\n', "   \n"]
    )
    twin = make_twin()

    assert twin.stream_read() == [{"a": 1}, "not json", {"a": 2}]


# --------------------------------------------------------------------------- #
# open and close
# --------------------------------------------------------------------------- #


def test_a_closed_provider_reads_again(make_twin, scripted_http_server) -> None:
    """``read`` opens an unopened provider, and a closed one is unopened.

    The async twin kept its closed session, so the next read raised
    ``RuntimeError: Session is closed`` where the sync twin reopened.
    """
    scripted_http_server.answer("GET", "/", json={"a": 1})
    twin = make_twin()
    twin.open()
    twin.close()

    assert twin.read() == {"a": 1}


def test_opening_an_open_provider_keeps_its_session(make_twin, scripted_http_server) -> None:
    """A second ``open`` replaced the session and left the first one open."""
    twin = make_twin()
    twin.open()
    first = twin.provider.session

    twin.open()

    assert twin.provider.session is first


def test_a_source_that_is_not_a_url_is_refused() -> None:
    """``IOConfig.source`` also carries a database's dict; HTTP cannot use one."""
    config = IOConfig(mode=IOMode.READ, format="json", source={"type": "memory"})
    for provider in (SyncHTTPProvider, AsyncHTTPProvider):
        with pytest.raises(ValueError, match="needs a URL"):
            provider(config)


def test_validate_asks_the_endpoint(make_twin, scripted_http_server) -> None:
    twin = make_twin()
    twin.open()

    scripted_http_server.answer("HEAD", "/", times=1)
    assert twin._run(twin.provider.validate) is True

    scripted_http_server.answer("HEAD", "/", status=404)
    assert twin._run(twin.provider.validate) is False


def test_the_twins_share_one_surface() -> None:
    assert_twin_types_agree(
        SyncHTTPProvider,
        AsyncHTTPProvider,
        members=["open", "close", "validate", "read", "write", "stream_read", "batch_read"],
    )
    # What each streams over is the flavour: an Iterator for the sync
    # provider, an AsyncIterator for the async one.
    assert_twin_types_agree(
        SyncHTTPProvider, AsyncHTTPProvider, members=["stream_write"], flavour_typed=["data_stream"]
    )
    assert_twin_types_agree(
        SyncHTTPProvider, AsyncHTTPProvider, members=["batch_write"], flavour_typed=["batches"]
    )


# --------------------------------------------------------------------------- #
# Chunked upload --- the async provider's own
# --------------------------------------------------------------------------- #


async def _chunks(*parts: bytes | str) -> AsyncIterator[bytes | str]:
    for part in parts:
        yield part


@pytest.mark.asyncio
async def test_a_chunked_upload_sends_its_body(scripted_http_server) -> None:
    """It raised before sending: it set ``Transfer-Encoding`` itself, and
    aiohttp refuses that alongside a body it chunks.
    """
    scripted_http_server.answer("POST", "/", json={})
    configured = {"Authorization": "Bearer t"}
    provider = AsyncHTTPProvider(
        IOConfig(
            mode=IOMode.WRITE,
            format="json",
            source=scripted_http_server.url + "/",
            headers=configured,
            timeout=5,
        )
    )
    callers = {"X-Upload": "1"}
    try:
        await provider.stream_write(
            _chunks(b"ab", "cd", b"ef"),
            upload_mode="chunked",
            content_type="text/csv",
            headers=callers,
        )
    finally:
        await provider.close()

    request = scripted_http_server.last
    assert request.body == b"abcdef"
    assert request.headers["Transfer-Encoding"] == "chunked"
    assert request.headers["Content-Type"] == "text/csv"
    assert request.headers["Authorization"] == "Bearer t", "configured headers not sent"
    assert request.headers["X-Upload"] == "1"
    assert configured == {"Authorization": "Bearer t"}, "the configured headers were changed"
    assert callers == {"X-Upload": "1"}, "the caller's headers were changed"


@pytest.mark.asyncio
async def test_a_chunked_upload_keeps_a_configured_content_type(scripted_http_server) -> None:
    """As ``write`` does: the configured type wins over the default, and a
    caller's ``Transfer-Encoding`` is dropped rather than refused by aiohttp.
    """
    scripted_http_server.answer("POST", "/", json={})
    provider = AsyncHTTPProvider(
        IOConfig(
            mode=IOMode.WRITE,
            format="json",
            source=scripted_http_server.url + "/",
            headers={"Content-Type": "text/csv"},
            timeout=5,
        )
    )
    try:
        await provider.stream_write(
            _chunks(b"a,b\n"), upload_mode="chunked", headers={"Transfer-Encoding": "chunked"}
        )
    finally:
        await provider.close()

    assert scripted_http_server.last.body == b"a,b\n"
    assert scripted_http_server.last.headers["Content-Type"] == "text/csv"


@pytest.mark.asyncio
async def test_a_file_uploads_in_chunks(scripted_http_server, tmp_path: Path) -> None:
    scripted_http_server.answer("POST", "/", json={})
    payload = bytes(range(256)) * 40
    source = tmp_path / "upload.bin"
    source.write_bytes(payload)
    provider = AsyncHTTPProvider(
        IOConfig(mode=IOMode.WRITE, format="json", source=scripted_http_server.url + "/", timeout=5)
    )
    try:
        await provider.chunked_upload_from_file(str(source), chunk_size=1000)
    finally:
        await provider.close()

    assert scripted_http_server.last.body == payload
    assert scripted_http_server.last.headers["Content-Type"] == "application/octet-stream"
