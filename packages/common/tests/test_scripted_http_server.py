"""``ScriptedHTTPServer`` answers as scripted and records what it received.

Driven through real clients: ``urllib`` for a synchronous caller and
``aiohttp`` for an asynchronous one.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import AsyncIterator
from urllib.error import HTTPError

import aiohttp
import pytest

from dataknobs_common.testing import RecordedRequest, ScriptedHTTPServer, ScriptedResponse


def _get(url: str, method: str = "GET", data: bytes | None = None) -> tuple[int, str, bytes]:
    request = urllib.request.Request(url, data=data, method=method)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, response.reason, response.read()
    except HTTPError as error:
        return error.code, error.reason, error.read()


def test_a_standing_answer_serves_every_request(scripted_http_server: ScriptedHTTPServer) -> None:
    scripted_http_server.answer("GET", "/orders", json=[{"id": 1}])

    for _ in range(3):
        status, _reason, body = _get(scripted_http_server.url + "/orders")
        assert (status, json.loads(body)) == (200, [{"id": 1}])
    assert scripted_http_server.last.headers.get("Host", "").startswith("127.0.0.1")


def test_answers_given_times_are_used_in_order_then_used_up(
    scripted_http_server: ScriptedHTTPServer,
) -> None:
    scripted_http_server.answer("GET", "/x", status=503, times=2)
    scripted_http_server.answer("GET", "/x", body="ok", times=1)

    statuses = [_get(scripted_http_server.url + "/x")[0] for _ in range(4)]

    assert statuses == [503, 503, 200, 404]


def test_answers_used_up_come_before_a_standing_answer(
    scripted_http_server: ScriptedHTTPServer,
) -> None:
    scripted_http_server.answer("*", "*", body="ok")
    scripted_http_server.answer("GET", "/x", status=503, times=2)
    scripted_http_server.answer("*", "*", status=404, times=1)

    statuses = [_get(scripted_http_server.url + "/x")[0] for _ in range(4)]

    assert statuses == [503, 503, 404, 200]


def test_a_new_standing_answer_replaces_the_one_before(
    scripted_http_server: ScriptedHTTPServer,
) -> None:
    scripted_http_server.answer("GET", "/", body="first")
    scripted_http_server.answer("GET", "/", body="second")

    assert _get(scripted_http_server.url + "/")[2] == b"second"


def test_an_exact_answer_comes_before_a_wildcard(scripted_http_server: ScriptedHTTPServer) -> None:
    scripted_http_server.answer("*", "*", body="any")
    scripted_http_server.answer("POST", "*", body="post")
    scripted_http_server.answer("*", "/a", body="a")
    scripted_http_server.answer("GET", "/a", body="get a")
    url = scripted_http_server.url

    assert _get(url + "/a")[2] == b"get a"
    assert _get(url + "/a", "DELETE")[2] == b"a"
    assert _get(url + "/b", "POST", b"")[2] == b"post"
    assert _get(url + "/b")[2] == b"any"


def test_an_answer_not_used_up_comes_before_any_standing_one_however_specific(
    scripted_http_server: ScriptedHTTPServer,
) -> None:
    scripted_http_server.answer("GET", "/x", body="ok")
    scripted_http_server.answer("GET", "/x?wait=1", body="waited")
    scripted_http_server.answer("*", "*", status=503, times=1)
    scripted_http_server.answer("GET", "/x", status=429, times=1)

    first = _get(scripted_http_server.url + "/x?wait=1")[0]
    second = _get(scripted_http_server.url + "/x?wait=1")[0]
    third = _get(scripted_http_server.url + "/x?wait=1")

    assert (first, second, third[0], third[2]) == (429, 503, 200, b"waited")


def test_among_answers_not_used_up_the_more_specific_goes_first(
    scripted_http_server: ScriptedHTTPServer,
) -> None:
    scripted_http_server.answer("GET", "*", status=500, times=1)
    scripted_http_server.answer("GET", "/x", status=201, times=1)

    statuses = [_get(scripted_http_server.url + "/x")[0] for _ in range(3)]

    assert statuses == [201, 500, 404]


def test_a_path_scripted_with_a_query_matches_only_that_query(
    scripted_http_server: ScriptedHTTPServer,
) -> None:
    scripted_http_server.answer("GET", "/health", body="any query")
    scripted_http_server.answer("GET", "/health?wait=yellow", body="waited")
    url = scripted_http_server.url

    assert _get(url + "/health?wait=yellow")[2] == b"waited"
    assert _get(url + "/health?wait=green")[2] == b"any query"
    assert _get(url + "/health")[2] == b"any query"
    assert scripted_http_server.last.path == "/health"


def test_a_request_nothing_answers_says_what_was_asked(
    scripted_http_server: ScriptedHTTPServer,
) -> None:
    status, _reason, body = _get(scripted_http_server.url + "/missing?x=1")

    assert status == 404
    assert json.loads(body) == {"error": "no answer scripted for GET /missing"}


def test_a_request_is_recorded_as_sent(scripted_http_server: ScriptedHTTPServer) -> None:
    scripted_http_server.answer("POST", "/items", status=201)
    request = urllib.request.Request(
        scripted_http_server.url + "/items?tag=a&tag=b&empty=",
        data=b'{"name": "x"}',
        headers={"Content-Type": "application/json", "X-Trace": "t1"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        assert response.status == 201

    (received,) = scripted_http_server.requests_to("/items", "post")
    assert isinstance(received, RecordedRequest)
    assert received.method == "POST"
    assert received.query == {"tag": ["a", "b"], "empty": [""]}
    assert received.headers["X-Trace"] == "t1"
    assert received.json() == {"name": "x"}
    assert scripted_http_server.requests_to("/items", "GET") == []
    assert scripted_http_server.requests_to(method="POST") == [received]


def test_the_status_phrase_and_headers_are_sent_as_scripted(
    scripted_http_server: ScriptedHTTPServer,
) -> None:
    scripted_http_server.answer(
        "GET", "/", status=502, reason="upstream said no", headers={"Retry-After": "3"}
    )

    with pytest.raises(HTTPError) as caught:
        urllib.request.urlopen(scripted_http_server.url + "/", timeout=5)

    assert caught.value.code == 502
    assert caught.value.reason == "upstream said no"
    assert caught.value.headers["Retry-After"] == "3"


def test_a_head_request_gets_no_body(scripted_http_server: ScriptedHTTPServer) -> None:
    scripted_http_server.answer("HEAD", "/", body="not sent")

    status, _reason, body = _get(scripted_http_server.url + "/", "HEAD")

    assert (status, body) == (200, b"")


def _exchange(server: ScriptedHTTPServer, raw: bytes) -> bytes:
    """Send ``raw`` on a socket of its own and read until the server closes it."""
    with socket.create_connection((server.host, server.port), timeout=5) as sock:
        sock.sendall(raw)
        sock.shutdown(socket.SHUT_WR)
        received = b""
        while chunk := sock.recv(4096):
            received += chunk
        return received


def test_a_head_request_for_a_streamed_answer_gets_no_body(
    scripted_http_server: ScriptedHTTPServer,
) -> None:
    scripted_http_server.answer("HEAD", "/stream", chunks=["not sent"])

    received = _exchange(
        scripted_http_server, b"HEAD /stream HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"
    )

    head, _, after = received.partition(b"\r\n\r\n")
    assert b"transfer-encoding: chunked" in head.lower()
    assert after == b""


@pytest.mark.parametrize(
    ("framing", "why"),
    [
        (b"Transfer-Encoding: chunked\r\n\r\nzz\r\nabc\r\n0\r\n\r\n", b"chunk size"),
        (b"Content-Length: ten\r\n\r\n", b"Content-Length"),
        (b"Content-Length: 10\r\n\r\nshort", b"ended after 5 of 10"),
    ],
)
def test_a_body_that_cannot_be_read_is_refused_not_recorded(
    scripted_http_server: ScriptedHTTPServer, framing: bytes, why: bytes
) -> None:
    scripted_http_server.answer("POST", "/upload", body="ok")

    received = _exchange(scripted_http_server, b"POST /upload HTTP/1.1\r\nHost: x\r\n" + framing)

    assert received.startswith(b"HTTP/1.1 400")
    assert why in received
    assert scripted_http_server.requests == []


def test_an_answer_may_not_set_the_headers_the_server_frames_it_with() -> None:
    for name in ("Content-Length", "transfer-encoding"):
        with pytest.raises(ValueError, match="frames each answer itself"):
            ScriptedResponse.of(body="ok", headers={name: "2"})


def test_stopping_closes_connections_clients_hold_and_ends_their_threads() -> None:
    before = set(threading.enumerate())
    server = ScriptedHTTPServer().start()
    server.answer("GET", "/", body="ok")
    server.answer("GET", "/slow", body="late", delay=30)
    idle = socket.create_connection((server.host, server.port), timeout=5)
    waiting = socket.create_connection((server.host, server.port), timeout=5)
    try:
        idle.sendall(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
        answered = b""
        while not answered.endswith(b"\r\n\r\nok"):
            answered += idle.recv(4096)
        assert answered.startswith(b"HTTP/1.1 200")
        waiting.sendall(b"GET /slow HTTP/1.1\r\nHost: x\r\n\r\n")
        deadline = time.monotonic() + 5
        while len(server.requests) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)

        started = time.monotonic()
        server.stop()

        assert time.monotonic() - started < 5
        assert set(threading.enumerate()) - before == set()
        assert idle.recv(4096) == b""
        assert waiting.recv(4096) == b""
    finally:
        idle.close()
        waiting.close()


def test_a_delayed_answer_waits_before_answering(
    scripted_http_server: ScriptedHTTPServer,
) -> None:
    scripted_http_server.answer("GET", "/slow", delay=0.05)

    started = time.monotonic()
    _get(scripted_http_server.url + "/slow")

    assert time.monotonic() - started >= 0.05


async def test_an_async_client_reads_a_streamed_answer_chunk_by_chunk(
    scripted_http_server: ScriptedHTTPServer,
) -> None:
    lines = ['{"n": 1}\n', '{"n": 2}\n', '{"n": 3}\n']
    scripted_http_server.answer(
        "GET", "/stream", chunks=lines, headers={"Content-Type": "application/x-ndjson"}
    )

    async with aiohttp.ClientSession() as session:
        async with session.get(scripted_http_server.url + "/stream") as response:
            assert response.headers["Transfer-Encoding"] == "chunked"
            received = [line async for line in response.content]

    assert received == [line.encode() for line in lines]


async def test_a_chunked_request_body_is_recorded_whole(
    scripted_http_server: ScriptedHTTPServer,
) -> None:
    scripted_http_server.answer("PUT", "/upload", status=204)

    async def pieces() -> AsyncIterator[bytes]:
        for piece in (b"one ", b"two ", b"three"):
            yield piece

    async with aiohttp.ClientSession() as session:
        async with session.put(scripted_http_server.url + "/upload", data=pieces()) as response:
            assert response.status == 204

    assert scripted_http_server.last.headers["Transfer-Encoding"] == "chunked"
    assert scripted_http_server.last.body == b"one two three"


def test_an_answer_cannot_have_two_bodies_or_answer_no_requests() -> None:
    with pytest.raises(ValueError, match="not both"):
        ScriptedResponse.of(json={}, body=b"x")
    with ScriptedHTTPServer() as server, pytest.raises(ValueError, match="at least 1"):
        server.answer("GET", "/", times=0)


def test_the_server_releases_its_port_when_stopped() -> None:
    with ScriptedHTTPServer() as server:
        url = server.url
        server.answer("GET", "/", body="up")
        assert _get(url + "/")[2] == b"up"

    with pytest.raises(OSError):
        urllib.request.urlopen(url + "/", timeout=1)


def test_the_server_works_where_pytest_is_not_installed() -> None:
    """Only the fixture needs pytest, and importing the package must not.

    ``None`` in ``sys.modules`` makes ``import pytest`` raise
    ``ModuleNotFoundError``, in a process that has not imported it already.
    """
    script = """
import sys
import urllib.request

sys.modules["pytest"] = None

from dataknobs_common.testing import ScriptedHTTPServer
from dataknobs_common.testing.scripted_http import scripted_http_server

assert scripted_http_server is None
with ScriptedHTTPServer() as server:
    server.answer("GET", "/", body="up")
    with urllib.request.urlopen(server.url + "/", timeout=5) as response:
        assert response.read() == b"up"
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60, check=False
    )

    assert result.returncode == 0, result.stderr
