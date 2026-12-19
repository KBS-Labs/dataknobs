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
``/api/tags``, ``/api/show`` and ``/api/version``, and a Models API's ``.../models``, each empty
until a test fills :attr:`VendorWireServer.ollama_tags` or
:attr:`VendorWireServer.listed_models`.
"""

from __future__ import annotations

import asyncio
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
    #: How ``GET /api/tags`` fails: ``"refused"`` (a 500), ``"timeout"`` (an
    #: answer after a second) or ``"malformed"`` (not the object it should be).
    ollama_tags_failure: str | None = None
    #: How many times ``GET /api/tags`` was asked for.
    ollama_tags_asked: int = 0
    #: Where to redirect every request that carries a prompt, with a 307: the
    #: kind a client follows by sending the body again.
    redirect_to: str | None = None
    #: What Ollama's ``POST /api/show`` answers for a model, by name. A model
    #: not named here gets a plain completion model's answer.
    ollama_show: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: What Ollama's ``GET /api/version`` answers; ``None`` is a server without it.
    ollama_version: Any = None
    #: Fields an Ollama reply adds to its last line: a server that forwarded
    #: the request says where (``remote_host``, ``remote_model``).
    ollama_reply_fields: dict[str, Any] = field(default_factory=dict)
    #: What a Models API (``GET .../models``) lists, one object per model.
    listed_models: list[dict[str, Any]] = field(default_factory=list)
    #: The visible answer. Empty with :attr:`output_tokens` raised is a model
    #: that spent its budget reasoning.
    answer: str = "ok"
    #: The completion tokens reported, when not the vendor's ordinary count.
    output_tokens: int | None = None
    #: The reasoning sent before the answer, in the pieces a stream carries it
    #: in; a buffered reply has them joined. Empty sends none.
    reasoning: list[str] = field(default_factory=list)
    #: Whether a Claude vendor also sends a redacted reasoning block.
    redacted_reasoning: bool = False
    #: The field an OpenAI-compatible server puts its reasoning in.
    openai_reasoning_key: str = "reasoning"
    #: The tool calls an Ollama reply makes. Streamed, the server sends them
    #: on a line of their own, before the last one (Ollama 0.40.11).
    ollama_tool_calls: list[dict[str, Any]] = field(default_factory=list)

    @property
    def base_url(self) -> str:
        return str(self.server.make_url("")).rstrip("/")

    @property
    def prompts_sent_to(self) -> list[str]:
        """The path of each request that carried a caller's text, in order."""
        metadata = ("/api/show", "/api/version", "/models")
        return [r.path for r in self.requests if not r.path.endswith(metadata)]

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
    body: dict[str, Any], model: str, wire: VendorWireServer
) -> tuple[bytes, str] | dict[str, Any]:
    usage = dict(_OPENAI_USAGE)
    if wire.output_tokens is not None:
        usage["completion_tokens"] = wire.output_tokens
    key = wire.openai_reasoning_key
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
            (None, chunk([{"index": 0, "delta": {"content": "", key: piece}}]))
            for piece in wire.reasoning
        ]
        events.append((None, chunk([{"index": 0, "delta": {"content": wire.answer[:1]}}])))
        if not wire.openai_stream_unfinished:
            # OpenAI may put the last of the content on the finish chunk.
            last = {"index": 0, "delta": {"content": wire.answer[1:]}, "finish_reason": "stop"}
            events.append((None, chunk([last])))
        # Usage is sent only when asked for, in a chunk of its own with no choices.
        if (body.get("stream_options") or {}).get("include_usage"):
            events.append((None, chunk([], usage=usage)))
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
                "message": {
                    "role": "assistant",
                    "content": wire.answer,
                    **({key: "".join(wire.reasoning)} if wire.reasoning else {}),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": usage,
    }


def _anthropic(
    body: dict[str, Any], model: str, wire: VendorWireServer
) -> tuple[bytes, str] | dict[str, Any]:
    output_tokens = 1 if wire.output_tokens is None else wire.output_tokens
    message: dict[str, Any] = {
        "id": "m",
        "type": "message",
        "role": "assistant",
        "model": model,
        "stop_sequence": None,
    }
    # Each block as the stream opens it, the deltas that fill it, and the
    # whole block a buffered reply carries.
    blocks: list[tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]] = []
    if wire.reasoning:
        blocks.append(
            (
                {"type": "thinking", "thinking": "", "signature": ""},
                [
                    *({"type": "thinking_delta", "thinking": piece} for piece in wire.reasoning),
                    {"type": "signature_delta", "signature": "sig"},
                ],
                {"type": "thinking", "thinking": "".join(wire.reasoning), "signature": "sig"},
            )
        )
    if wire.redacted_reasoning:
        redacted = {"type": "redacted_thinking", "data": "opaque"}
        blocks.append((redacted, [], redacted))
    if wire.answer:
        blocks.append(
            (
                {"type": "text", "text": ""},
                [{"type": "text_delta", "text": wire.answer}],
                {"type": "text", "text": wire.answer},
            )
        )
    if not body.get("stream"):
        return {
            **message,
            "content": [whole for _, _, whole in blocks],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": output_tokens},
        }
    start = {
        **message,
        "content": [],
        "stop_reason": None,
        "usage": {"input_tokens": 1, "output_tokens": 0},
    }
    payloads: list[dict[str, Any]] = [{"type": "message_start", "message": start}]
    for index, (opened, deltas, _) in enumerate(blocks):
        payloads.append({"type": "content_block_start", "index": index, "content_block": opened})
        payloads += [
            {"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas
        ]
        payloads.append({"type": "content_block_stop", "index": index})
    payloads.append(
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": output_tokens},
        }
    )
    payloads.append({"type": "message_stop"})
    return _sse([(payload["type"], payload) for payload in payloads]), "text/event-stream"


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


def _ollama(
    body: dict[str, Any], model: str, wire: VendorWireServer
) -> tuple[bytes, str] | dict[str, Any]:
    final = {"model": model, "done": True, "done_reason": "stop", **OLLAMA_TIMINGS}
    final.update(wire.ollama_reply_fields)
    if wire.output_tokens is not None:
        final["eval_count"] = wire.output_tokens

    def message(content: str, **extra: Any) -> dict[str, Any]:
        return {"role": "assistant", "content": content, **extra}

    calls = {"tool_calls": wire.ollama_tool_calls} if wire.ollama_tool_calls else {}
    if not body.get("stream"):
        thought = {"thinking": "".join(wire.reasoning)} if wire.reasoning else {}
        return {"message": message(wire.answer, **thought, **calls), **final}
    messages = [message("", thinking=piece) for piece in wire.reasoning]
    if wire.answer:
        messages.append(message(wire.answer))
    if calls:
        messages.append(message("", **calls))
    lines: list[dict[str, Any]] = [{"message": part, "done": False} for part in messages]
    lines.append({"message": message(""), **final})
    return "".join(json.dumps(line) + "\n" for line in lines).encode(), "application/x-ndjson"


_BEDROCK_USAGE = {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}


def _bedrock_usage(wire: VendorWireServer) -> dict[str, int]:
    if wire.output_tokens is None:
        return _BEDROCK_USAGE
    return {**_BEDROCK_USAGE, "outputTokens": wire.output_tokens}


def _bedrock(_body: dict[str, Any], wire: VendorWireServer) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    if wire.reasoning:
        text = {"text": "".join(wire.reasoning), "signature": "sig"}
        content.append({"reasoningContent": {"reasoningText": text}})
    if wire.redacted_reasoning:
        # A blob, which the JSON wire carries base64-encoded.
        content.append({"reasoningContent": {"redactedContent": "b3BhcXVl"}})
    if wire.answer:
        content.append({"text": wire.answer})
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": "end_turn",
        "usage": _bedrock_usage(wire),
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


def _bedrock_stream(_body: dict[str, Any], wire: VendorWireServer) -> tuple[bytes, str]:
    blocks: list[list[dict[str, Any]]] = []
    if wire.reasoning:
        pieces: list[dict[str, Any]] = [{"text": piece} for piece in wire.reasoning]
        blocks.append([{"reasoningContent": part} for part in [*pieces, {"signature": "sig"}]])
    if wire.redacted_reasoning:
        blocks.append([{"reasoningContent": {"redactedContent": "b3BhcXVl"}}])
    if wire.answer:
        blocks.append([{"text": wire.answer}])
    events: list[tuple[str, dict[str, Any]]] = [("messageStart", {"role": "assistant"})]
    for index, deltas in enumerate(blocks):
        events += [
            ("contentBlockDelta", {"contentBlockIndex": index, "delta": delta}) for delta in deltas
        ]
        events.append(("contentBlockStop", {"contentBlockIndex": index}))
    events.append(("messageStop", {"stopReason": "end_turn"}))
    events.append(("metadata", {"usage": _bedrock_usage(wire), "metrics": {"latencyMs": 1}}))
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
            holder[0].ollama_tags_asked += 1
            failure = holder[0].ollama_tags_failure
            if failure == "refused":
                return web.json_response({"error": "unavailable"}, status=500)
            if failure == "malformed":
                return web.json_response(["not", "an", "object"])
            if failure == "timeout":
                await asyncio.sleep(1)
            return web.json_response({"models": holder[0].ollama_tags})
        if path == "/api/version" and holder[0].ollama_version is not None:
            return web.json_response({"version": holder[0].ollama_version})
        body = await request.json() if request.can_read_body else {}
        holder[0].requests.append(RecordedRequest(path, body))
        if holder[0].redirect_to is not None and path in holder[0].prompts_sent_to:
            return web.Response(status=307, headers={"Location": holder[0].redirect_to + path})
        if holder[0].refusals:
            status, error = holder[0].refusals.pop(0)
            return web.json_response(error, status=status)
        answer: tuple[bytes, str] | dict[str, Any] | list[Any]
        model = holder[0].answered_model or body.get("model", "m")
        if path.endswith("/chat/completions"):
            answer = _openai(body, model, holder[0])
        elif path.endswith("/messages"):
            answer = _anthropic(body, model, holder[0])
        elif path == "/api/chat":
            answer = _ollama(body, model, holder[0])
        elif path.endswith("/converse"):
            answer = _bedrock(body, holder[0])
        elif path.endswith("/converse-stream"):
            answer = _bedrock_stream(body, holder[0])
        elif path.endswith("/invoke"):
            answer = {"embedding": [1.0, 0.0]}
        elif path == "/api/show":
            plain = {"capabilities": ["completion"], "model_info": {"llama.context_length": 4096}}
            answer = holder[0].ollama_show.get(model, plain)
        elif path.endswith("/models"):
            answer = {
                "data": holder[0].listed_models,
                "has_more": False,
                "first_id": None,
                "last_id": None,
            }
        elif path == "/api/embed":
            answer = {"embeddings": [[1.0, 0.0]], **holder[0].ollama_reply_fields}
        elif path.endswith("/embeddings"):
            answer = {"data": [{"embedding": [1.0, 0.0], "index": 0}], "model": model}
        elif path.startswith("/hf/") and isinstance(body.get("inputs"), list):
            answer = [[1.0, 0.0]]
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
