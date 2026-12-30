# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""A real local HTTP server that answers as a test scripts it, and records requests.

A test that would patch ``requests.Session`` or an HTTP client points the code
under test at this server instead, so the request goes through the real client
and the real transport, and what the server received can be asserted on.

The server runs on a thread of its own, so it serves synchronous clients
(``requests``, ``urllib``) and asynchronous ones (``aiohttp``, ``httpx``)
alike, from inside or outside an event loop.

This module is a pytest11 plugin (registered in
``packages/common/pyproject.toml``), so the :func:`scripted_http_server`
fixture is available to any package depending on ``dataknobs-common``:

    def test_reads_orders(scripted_http_server):
        scripted_http_server.answer("GET", "/orders", json=[{"id": 1}])
        assert fetch_orders(scripted_http_server.url) == [{"id": 1}]
        assert scripted_http_server.last.headers["Accept"] == "application/json"

Answers are chosen by method and path. A path is matched without its query
string, which is recorded separately, unless the path scripted carries one:
``"/health?wait=yellow"`` matches that query string exactly, as written.
``"*"`` as the method or the path matches any.

An answer given ``times=`` serves that many requests and is then used up; one
without is a standing answer, serving every request it matches, and a new
standing answer for a method and path replaces the one before. A request is
answered by the most specific answer not yet used up, and only when there is
none by the most specific standing answer. So "the next request is refused"
can be scripted with ``("*", "*", times=1)`` over standing answers for exact
paths. Most specific first, the order is: the path with its query string (the
method, then ``"*"``), the method and path, ``"*"`` and the path, the method
and ``"*"``, then ``"*"`` and ``"*"``. Answers not yet used up for the same
method and path are used in the order they were given.

A request nothing answers gets a 404 whose JSON body says what was asked. A
request whose body cannot be read (a chunk size or ``Content-Length`` that is
not a number, or a body cut short) gets a 400 saying why, and is not recorded.

Stopping the server closes the connections clients still hold open and waits
for their threads, so nothing it started outlives it.
"""

from __future__ import annotations

import json as jsonlib
import socket
import sys
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Any, Self
from urllib.parse import parse_qs, urlsplit

__all__ = [
    "RecordedRequest",
    "ScriptedHTTPServer",
    "ScriptedResponse",
    "scripted_http_server",
]

_ANY = "*"

# The server frames every answer itself, so an answer may not set these.
_FRAMING_HEADERS = frozenset({"content-length", "transfer-encoding"})


class _UnreadableBodyError(ValueError):
    """A request's body could not be read as its headers say it is framed."""


@dataclass(frozen=True)
class ScriptedResponse:
    """One answer the server gives.

    Attributes:
        status: The HTTP status.
        body: The body sent. Ignored when ``chunks`` is given.
        headers: Headers sent with it. ``Content-Type`` defaults to
            ``application/json`` for an answer built with ``json=``.
        reason: The status line's phrase, when not the standard one for
            ``status``.
        delay: Seconds to wait before answering, as a slow server does.
        chunks: Sent one at a time with ``Transfer-Encoding: chunked``, as a
            server streams an answer (server-sent events, newline-delimited
            JSON).
    """

    status: int = 200
    body: bytes = b""
    headers: Mapping[str, str] = field(default_factory=dict)
    reason: str | None = None
    delay: float = 0.0
    chunks: Sequence[bytes] | None = None

    # Compared field by field; its headers are a dict, so it has no hash. mypy
    # reads a body ``__hash__ = None`` as an override of ``object.__hash__``.
    __hash__ = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        """Refuse framing headers, which the server sets itself.

        Raises:
            ValueError: ``headers`` names ``Content-Length`` or
                ``Transfer-Encoding``.
        """
        framing = sorted(n for n in self.headers if n.lower() in _FRAMING_HEADERS)
        if framing:
            raise ValueError(
                f"the server frames each answer itself; do not set {', '.join(framing)}"
            )

    @classmethod
    def of(
        cls,
        status: int = 200,
        *,
        json: Any = None,
        body: bytes | str | None = None,
        headers: Mapping[str, str] | None = None,
        reason: str | None = None,
        delay: float = 0.0,
        chunks: Sequence[bytes | str] | None = None,
    ) -> ScriptedResponse:
        """Build an answer from a JSON value, text or bytes.

        Raises:
            ValueError: Both ``json`` and ``body`` are given.
        """
        if json is not None and body is not None:
            raise ValueError("an answer has a json body or a raw body, not both")
        sent = dict(headers or {})
        if json is not None:
            raw = jsonlib.dumps(json).encode()
            sent.setdefault("Content-Type", "application/json")
        elif isinstance(body, str):
            raw = body.encode()
        else:
            raw = body or b""
        return cls(
            status=status,
            body=raw,
            headers=sent,
            reason=reason,
            delay=delay,
            chunks=None
            if chunks is None
            else [c.encode() if isinstance(c, str) else c for c in chunks],
        )


@dataclass(frozen=True)
class RecordedRequest:
    """One request the server received.

    Attributes:
        method: ``GET``, ``POST``, ...
        path: The path, without its query string.
        query: The query string's parameters, each with every value given.
        headers: The request's headers.
        body: The request's body, with any chunked encoding removed.
    """

    method: str
    path: str
    query: dict[str, list[str]]
    headers: dict[str, str]
    body: bytes

    # Compared field by field; its query and headers are dicts, so it has no
    # hash. mypy reads a body ``__hash__ = None`` as above.
    __hash__ = None  # type: ignore[assignment]

    def json(self) -> Any:
        """The body, read as JSON."""
        return jsonlib.loads(self.body)


@dataclass
class _Answer:
    response: ScriptedResponse
    remaining: int


class _Handler(BaseHTTPRequestHandler):
    server: ScriptedHTTPServer
    # Chunked answers need 1.1; every other answer carries Content-Length.
    protocol_version = "HTTP/1.1"

    def _handle(self) -> None:
        split = urlsplit(self.path)
        try:
            body = self._read_body()
        except _UnreadableBodyError as refused:
            self.send_error(400, f"unreadable request body: {refused}")
            self.close_connection = True
            return
        request = RecordedRequest(
            method=self.command,
            path=split.path,
            query=parse_qs(split.query, keep_blank_values=True),
            headers=dict(self.headers.items()),
            body=body,
        )
        response = self.server._record_and_choose(request, self.path)
        if response.delay and self.server._stopping.wait(response.delay):
            self.close_connection = True
            return
        self.send_response(response.status, response.reason)
        for name, value in response.headers.items():
            self.send_header(name, value)
        if response.chunks is not None:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Content-Length", str(len(response.body)))
        self.end_headers()
        if self.command == "HEAD":
            return
        if response.chunks is None:
            self.wfile.write(response.body)
            return
        for chunk in response.chunks:
            if chunk:
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")

    def _read_exactly(self, size: int) -> bytes:
        data = self.rfile.read(size)
        if len(data) < size:
            raise _UnreadableBodyError(f"the body ended after {len(data)} of {size} bytes")
        return data

    def _read_body(self) -> bytes:
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            parts: list[bytes] = []
            while True:
                line = self.rfile.readline()
                field_ = line.split(b";")[0].strip()
                try:
                    size = int(field_, 16)
                except ValueError:
                    raise _UnreadableBodyError(
                        f"chunk size {field_!r} is not a hex number"
                    ) from None
                if size == 0:
                    # Trailers, ended by an empty line
                    while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                        pass
                    return b"".join(parts)
                parts.append(self._read_exactly(size))
                self.rfile.readline()
        length = self.headers.get("Content-Length")
        if length is None:
            return b""
        if not length.strip().isdigit():
            raise _UnreadableBodyError(f"Content-Length {length!r} is not a number")
        return self._read_exactly(int(length))

    # Names BaseHTTPRequestHandler dispatches on.
    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = _handle  # noqa: N815

    def log_message(self, format: str, *args: Any) -> None:
        """Say nothing per request."""


class ScriptedHTTPServer(ThreadingHTTPServer):
    """A local HTTP server on a free port, answering as scripted.

    Use it as a context manager, which starts and stops it, or through the
    :func:`scripted_http_server` fixture.
    """

    # Handler threads are daemons, so a server never stopped cannot hold the
    # interpreter open. ``socketserver`` keeps no daemon thread to join, so the
    # server keeps its own, and ``stop`` joins them.
    daemon_threads = True

    def __init__(self, host: str = "127.0.0.1") -> None:
        super().__init__((host, 0), _Handler)
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._connections: set[socket.socket] = set()
        self._handlers: list[threading.Thread] = []
        self._limited: dict[tuple[str, str], list[_Answer]] = {}
        self._standing: dict[tuple[str, str], ScriptedResponse] = {}
        self._requests: list[RecordedRequest] = []
        self._thread: threading.Thread | None = None

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> Self:
        """Start serving on a thread of its own."""
        if self._thread is None:
            # ``shutdown`` waits out one poll, half a second unless told otherwise
            self._thread = threading.Thread(
                target=self.serve_forever, args=(0.01,), name="scripted-http", daemon=True
            )
            self._thread.start()
        return self

    def stop(self) -> None:
        """Stop serving, close every connection, and release the port.

        A connection a client still holds open is closed from this end, and
        an answer still waiting out its ``delay`` is abandoned, so the handler
        threads end and are joined.
        """
        self._stopping.set()
        if self._thread is not None:
            self.shutdown()
            self._thread.join(timeout=5)
            self._thread = None
        with self._lock:
            open_now = list(self._connections)
        for connection in open_now:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # the client closed it first
        with self._lock:
            handlers, self._handlers = self._handlers, []
        for handler in handlers:
            handler.join(timeout=5)
        self.server_close()

    # -- connections ---------------------------------------------------------

    def process_request(self, request: Any, client_address: Any) -> None:
        """Serve the connection on a thread, both tracked so ``stop`` ends them."""
        handler = threading.Thread(
            target=self.process_request_thread,
            args=(request, client_address),
            name="scripted-http-connection",
            daemon=True,
        )
        with self._lock:
            self._connections.add(request)
            self._handlers = [t for t in self._handlers if t.is_alive()]
            self._handlers.append(handler)
        handler.start()

    def shutdown_request(self, request: Any) -> None:
        """Forget the connection as it closes."""
        with self._lock:
            self._connections.discard(request)
        super().shutdown_request(request)

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Say nothing when a client goes away mid-answer; report anything else."""
        if isinstance(sys.exc_info()[1], ConnectionError):
            return
        super().handle_error(request, client_address)

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    # -- where it is ---------------------------------------------------------

    @property
    def host(self) -> str:
        return str(self.server_address[0])

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    @property
    def url(self) -> str:
        """``http://host:port``, with no trailing slash."""
        return f"http://{self.host}:{self.port}"

    # -- scripting -----------------------------------------------------------

    def answer(
        self,
        method: str,
        path: str,
        response: ScriptedResponse | None = None,
        *,
        times: int | None = None,
        status: int = 200,
        json: Any = None,
        body: bytes | str | None = None,
        headers: Mapping[str, str] | None = None,
        reason: str | None = None,
        delay: float = 0.0,
        chunks: Sequence[bytes | str] | None = None,
    ) -> None:
        """Answer requests for ``method`` and ``path``.

        Args:
            method: The method, or ``"*"`` for any.
            path: The path, or ``"*"`` for any. Without a query string it
                matches any query; with one, only that query string.
            response: The answer, built beforehand; otherwise it is built
                from the keyword arguments, as :meth:`ScriptedResponse.of`.
            times: How many requests it answers before it is used up. None
                makes it the standing answer for ``method`` and ``path``,
                replacing any before it.

        Raises:
            ValueError: ``times`` is less than 1.
        """
        if times is not None and times < 1:
            raise ValueError("times must be at least 1")
        if response is None:
            response = ScriptedResponse.of(
                status,
                json=json,
                body=body,
                headers=headers,
                reason=reason,
                delay=delay,
                chunks=chunks,
            )
        key = (method.upper() if method != _ANY else _ANY, path)
        with self._lock:
            if times is None:
                self._standing[key] = response
            else:
                self._limited.setdefault(key, []).append(_Answer(response, times))

    def _record_and_choose(self, request: RecordedRequest, target: str) -> ScriptedResponse:
        with_query = ((request.method, target), (_ANY, target)) if target != request.path else ()
        keys = (
            *with_query,
            (request.method, request.path),
            (_ANY, request.path),
            (request.method, _ANY),
            (_ANY, _ANY),
        )
        with self._lock:
            self._requests.append(request)
            for key in keys:
                for answer in self._limited.get(key, ()):
                    if answer.remaining > 0:
                        answer.remaining -= 1
                        return answer.response
            for key in keys:
                if key in self._standing:
                    return self._standing[key]
        return ScriptedResponse.of(
            404, json={"error": f"no answer scripted for {request.method} {request.path}"}
        )

    # -- what it received ----------------------------------------------------

    @property
    def requests(self) -> list[RecordedRequest]:
        """Every request received, in order (a copy)."""
        with self._lock:
            return list(self._requests)

    def requests_to(self, path: str = _ANY, method: str | None = None) -> list[RecordedRequest]:
        """The requests for ``path`` (``"*"``: any), of ``method`` if given."""
        return [
            r
            for r in self.requests
            if path in (_ANY, r.path) and (method is None or r.method == method.upper())
        ]

    @property
    def last(self) -> RecordedRequest:
        """The last request received.

        Raises:
            AssertionError: None was received.
        """
        received = self.requests
        assert received, "the server received no request"
        return received[-1]


try:
    import pytest

    @pytest.fixture
    def scripted_http_server() -> Iterator[ScriptedHTTPServer]:
        """A started :class:`ScriptedHTTPServer`, stopped after the test."""
        with ScriptedHTTPServer() as server:
            yield server

except ImportError:
    # pytest not installed: the fixture is unavailable. ScriptedHTTPServer
    # does not use pytest and stays usable.
    scripted_http_server = None  # type: ignore[assignment]
