"""A local HTTP server that answers as each vendor's chat API does, and records requests.

The providers are pointed at it through their own configuration (``api_base``,
or Bedrock's ``options["endpoint_url"]``), so a request goes through the real
SDK or the real ``aiohttp`` session: an argument the SDK does not take raises
there, as it would against the vendor, and what reaches the server is the body
the vendor would read.

Answers are small, but each carries every field the vendor reports that a
provider reads (usage, ``system_fingerprint``, Ollama's durations), in both its
buffered and its streamed shape, so a streamed answer can be compared with the
buffered one field by field. Bedrock's ``converse_stream`` is served in AWS's
binary event-stream encoding (:func:`_aws_event`).

The model listings a provider reads its metadata from are served too: Ollama's
``/api/tags`` and ``/api/show``, and a Models API's ``.../models``, each empty
until a test fills :attr:`VendorWireServer.ollama_tags` or
:attr:`VendorWireServer.listed_models`.
"""

from __future__ import annotations

import binascii
import json
import struct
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
    #: The model the vendor says answered, when it is not the one requested
    #: (an alias served by a dated snapshot). ``None`` echoes the request's.
    answered_model: str | None = None
    #: An OpenAI stream that ends with no chunk carrying ``finish_reason``,
    #: as a server that drops the end of an answer sends it.
    openai_stream_unfinished: bool = False
    #: What Ollama's ``GET /api/tags`` lists, entry by entry as the server
    #: sends them (``name``, ``digest``, ``size``, ``details``). Mutable, so
    #: a test can re-pull a model between two reads.
    ollama_tags: list[dict[str, Any]] = field(default_factory=list)
    #: What a Models API (``GET .../models``) lists, one object per model.
    listed_models: list[dict[str, Any]] = field(default_factory=list)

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


_OPENAI_USAGE = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
_OPENAI_FINGERPRINT = "fp_wire"


def _openai(
    body: dict[str, Any], model: str, *, unfinished: bool = False
) -> tuple[bytes, str] | dict[str, Any]:
    if body.get("stream"):

        def chunk(choices: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
            return {
                "id": "c",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": model,
                "system_fingerprint": _OPENAI_FINGERPRINT,
                "choices": choices,
                **extra,
            }

        events: list[tuple[str | None, dict[str, Any] | str]] = [
            (None, chunk([{"index": 0, "delta": {"content": "o"}, "finish_reason": None}])),
        ]
        if not unfinished:
            # OpenAI may put the last of the content on the finish chunk.
            events.append(
                (None, chunk([{"index": 0, "delta": {"content": "k"}, "finish_reason": "stop"}]))
            )
        # Usage is sent only when asked for, in a chunk of its own with no choices.
        if (body.get("stream_options") or {}).get("include_usage"):
            events.append((None, chunk([], usage=_OPENAI_USAGE)))
        events.append((None, "[DONE]"))
        return _sse(events), "text/event-stream"
    return {
        "id": "c",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "system_fingerprint": _OPENAI_FINGERPRINT,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": _OPENAI_USAGE,
    }


def _anthropic(body: dict[str, Any], model: str) -> tuple[bytes, str] | dict[str, Any]:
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


#: What Ollama reports on a reply's last line: nanoseconds and tokens.
OLLAMA_TIMINGS = {
    "total_duration": 614_000_000,
    "load_duration": 563_000_000,
    "prompt_eval_count": 11,
    "prompt_eval_cached_count": 6,
    "prompt_eval_duration": 21_000_000,
    "eval_count": 3,
    "eval_duration": 29_000_000,
}


def _ollama(body: dict[str, Any], model: str) -> tuple[bytes, str] | dict[str, Any]:
    final = {
        "model": model,
        "message": {"role": "assistant", "content": "" if body.get("stream") else "ok"},
        "done": True,
        "done_reason": "stop",
        **OLLAMA_TIMINGS,
    }
    if body.get("stream"):
        first = {"message": {"role": "assistant", "content": "ok"}, "done": False}
        lines = "\n".join(json.dumps(line) for line in (first, final)) + "\n"
        return lines.encode(), "application/x-ndjson"
    return final


_BEDROCK_USAGE = {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}


def _bedrock(_body: dict[str, Any]) -> dict[str, Any]:
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
        "stopReason": "end_turn",
        "usage": _BEDROCK_USAGE,
        "metrics": {"latencyMs": 1},
    }


def _aws_event(event_type: str, payload: dict[str, Any]) -> bytes:
    """One message of AWS's binary event stream, as botocore decodes it.

    A prelude (total length, headers length, CRC32 of those eight bytes), the
    headers (name, type 7 for a string, length-prefixed value), the JSON
    payload, and a CRC32 of everything before it.
    """
    headers = b""
    for name, value in (
        (":event-type", event_type),
        (":content-type", "application/json"),
        (":message-type", "event"),
    ):
        raw_name, raw_value = name.encode(), value.encode()
        headers += struct.pack(">B", len(raw_name)) + raw_name
        headers += struct.pack(">BH", 7, len(raw_value)) + raw_value
    body = json.dumps(payload).encode()
    total = 12 + len(headers) + len(body) + 4
    prelude = struct.pack(">II", total, len(headers))
    prelude += struct.pack(">I", binascii.crc32(prelude))
    message = prelude + headers + body
    return message + struct.pack(">I", binascii.crc32(message))


def _bedrock_stream(_body: dict[str, Any]) -> tuple[bytes, str]:
    events = [
        ("messageStart", {"role": "assistant"}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "ok"}}),
        ("contentBlockStop", {"contentBlockIndex": 0}),
        ("messageStop", {"stopReason": "end_turn"}),
        ("metadata", {"usage": _BEDROCK_USAGE, "metrics": {"latencyMs": 1}}),
    ]
    return (
        b"".join(_aws_event(name, payload) for name, payload in events),
        "application/vnd.amazon.eventstream",
    )


async def start_vendor_wire_server() -> VendorWireServer:
    """Start the server; the caller closes ``.server``."""
    holder: list[VendorWireServer] = []

    async def handle(request: web.Request) -> web.StreamResponse:
        path = request.path
        if path == "/api/tags":
            return web.json_response({"models": holder[0].ollama_tags})
        body = await request.json() if request.can_read_body else {}
        holder[0].requests.append(RecordedRequest(path, body))
        if holder[0].refusals:
            status, error = holder[0].refusals.pop(0)
            return web.json_response(error, status=status)
        answer: tuple[bytes, str] | dict[str, Any] | list[dict[str, Any]]
        model = holder[0].answered_model or body.get("model", "m")
        if path.endswith("/chat/completions"):
            answer = _openai(body, model, unfinished=holder[0].openai_stream_unfinished)
        elif path.endswith("/messages"):
            answer = _anthropic(body, model)
        elif path == "/api/chat":
            answer = _ollama(body, model)
        elif path.endswith("/converse"):
            answer = _bedrock(body)
        elif path.endswith("/converse-stream"):
            answer = _bedrock_stream(body)
        elif path == "/api/show":
            answer = {"capabilities": ["completion"], "model_info": {"llama.context_length": 4096}}
        elif path.endswith("/models"):
            answer = {
                "data": holder[0].listed_models,
                "has_more": False,
                "first_id": None,
                "last_id": None,
            }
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
