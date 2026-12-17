"""A local HTTP server that answers as each vendor's chat API does, and records requests.

The providers are pointed at it through their own configuration (``api_base``,
or Bedrock's ``options["endpoint_url"]``), so a request goes through the real
SDK or the real ``aiohttp`` session: an argument the SDK does not take raises
there, as it would against the vendor, and what reaches the server is the body
the vendor would read.

Answers are the smallest each client parses. Bedrock's ``converse_stream``
speaks AWS's binary event stream and is not served; a streaming Bedrock request
is checked against botocore's own input shape instead.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestServer


@dataclass
class RecordedRequest:
    """One request the server received."""

    path: str
    body: dict[str, Any]


@dataclass
class VendorWireServer:
    """The running server and what it has received."""

    server: TestServer
    requests: list[RecordedRequest] = field(default_factory=list)
    #: Answers to give, in order, before the vendor's ordinary one: each a
    #: status and a JSON body, as the vendor refuses a request.
    refusals: list[tuple[int, dict[str, Any]]] = field(default_factory=list)

    @property
    def base_url(self) -> str:
        return str(self.server.make_url("")).rstrip("/")

    @property
    def last(self) -> RecordedRequest:
        assert self.requests, "the server received no request"
        return self.requests[-1]


def _sse(events: list[tuple[str | None, dict[str, Any] | str]]) -> bytes:
    chunks = []
    for name, data in events:
        text = data if isinstance(data, str) else json.dumps(data)
        prefix = f"event: {name}\n" if name else ""
        chunks.append(f"{prefix}data: {text}\n\n")
    return "".join(chunks).encode()


async def _stream(request: web.Request, body: bytes, content_type: str) -> web.StreamResponse:
    response = web.StreamResponse(headers={"Content-Type": content_type})
    await response.prepare(request)
    await response.write(body)
    await response.write_eof()
    return response


def _openai(body: dict[str, Any]) -> tuple[bytes, str] | dict[str, Any]:
    if body.get("stream"):
        chunk = {
            "id": "c",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": body.get("model", "m"),
            "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
        }
        return _sse([(None, chunk), (None, "[DONE]")]), "text/event-stream"
    return {
        "id": "c",
        "object": "chat.completion",
        "created": 0,
        "model": body.get("model", "m"),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _anthropic(body: dict[str, Any]) -> tuple[bytes, str] | dict[str, Any]:
    model = body.get("model", "m")
    if body.get("stream"):
        return (
            _sse(
                [
                    (
                        "message_start",
                        {
                            "type": "message_start",
                            "message": {
                                "id": "m",
                                "type": "message",
                                "role": "assistant",
                                "model": model,
                                "content": [],
                                "stop_reason": None,
                                "stop_sequence": None,
                                "usage": {"input_tokens": 1, "output_tokens": 0},
                            },
                        },
                    ),
                    (
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": 0,
                            "content_block": {"type": "text", "text": ""},
                        },
                    ),
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "text_delta", "text": "ok"},
                        },
                    ),
                    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                    (
                        "message_delta",
                        {
                            "type": "message_delta",
                            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                            "usage": {"output_tokens": 1},
                        },
                    ),
                    ("message_stop", {"type": "message_stop"}),
                ]
            ),
            "text/event-stream",
        )
    return {
        "id": "m",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def _ollama(body: dict[str, Any]) -> tuple[bytes, str] | dict[str, Any]:
    final = {
        "model": body.get("model", "m"),
        "message": {"role": "assistant", "content": "" if body.get("stream") else "ok"},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 1,
        "eval_count": 1,
    }
    if body.get("stream"):
        first = {"message": {"role": "assistant", "content": "ok"}, "done": False}
        lines = "\n".join(json.dumps(line) for line in (first, final)) + "\n"
        return lines.encode(), "application/x-ndjson"
    return final


def _bedrock(_body: dict[str, Any]) -> dict[str, Any]:
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        "metrics": {"latencyMs": 1},
    }


async def start_vendor_wire_server() -> VendorWireServer:
    """Start the server; the caller closes ``.server``."""
    holder: list[VendorWireServer] = []

    async def handle(request: web.Request) -> web.StreamResponse:
        path = request.path
        if path == "/api/tags":
            return web.json_response({"models": []})
        body = await request.json() if request.can_read_body else {}
        holder[0].requests.append(RecordedRequest(path, body))
        if holder[0].refusals:
            status, error = holder[0].refusals.pop(0)
            return web.json_response(error, status=status)
        answer: tuple[bytes, str] | dict[str, Any] | list[dict[str, Any]]
        if path.endswith("/chat/completions"):
            answer = _openai(body)
        elif path.endswith("/messages"):
            answer = _anthropic(body)
        elif path == "/api/chat":
            answer = _ollama(body)
        elif path.endswith("/converse"):
            answer = _bedrock(body)
        elif path.startswith("/hf/"):
            answer = [{"generated_text": "ok"}]
        else:
            return web.json_response({"error": f"no route {path}"}, status=404)
        if isinstance(answer, tuple):
            return await _stream(request, *answer)
        return web.json_response(answer)

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handle)
    server = TestServer(app)
    await server.start_server()
    wire = VendorWireServer(server)
    holder.append(wire)
    return wire
