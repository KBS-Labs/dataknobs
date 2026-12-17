# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Delivery seam for the shared monolithic tool-execution loop.

``DynaBot`` runs the *same* cap / wall-clock-timeout / execute / budget /
LLM-re-call / cap-warning lifecycle in two non-phased delivery modes:
buffered (``chat``) and streaming (``stream_chat``).  Historically each mode
carried its own hand-written copy of that skeleton, so a loop-control change
had to be made — and could silently drift — in two places.

This module factors the skeleton into a single async-generator core
(``DynaBot._run_monolithic_tool_loop``) plus the ``_ToolLoopDelivery`` seam
defined here.  The core owns the control flow; a delivery object owns *only*
the axes on which the two modes genuinely differ:

* where the pending tool_calls come from (``has_pending`` / ``pending_calls``);
* how intermediate usage is accumulated (buffered vs streaming accounting);
* whether pending is cleared *before* the budget gate (streaming only);
* how the LLM is re-invoked (a buffered ``complete`` with a per-call deadline
  vs a streaming ``stream_complete`` whose chunks are yielded through);
* the exact warning strings emitted per mode.

The same core also runs inside a phased strategy's reply.
``_TurnToolRunner`` is the
:class:`~dataknobs_bots.reasoning.base.ToolCallRunner` the bot hands a phased
strategy for each turn. A wizard stage passes it a reply whose tool calls its
strategy does not run, and the runner drives the core with a delivery built
on that reply's call: the re-call keywords and the tools' extra context come
from the call, read afresh for each re-call.

Two asymmetries are **load-bearing behavior** and are preserved deliberately,
not tidied away:

* Streaming clears pending *before* the budget check, so a budget-break leaves
  ``has_pending()`` false and flags no orphan; buffered never clears, so its
  budget-break flags an orphan.  ``clear_pending_after_execute`` placement in
  the core encodes this.
* The buffered re-call wraps ``complete`` in ``asyncio.wait_for`` and breaks on
  a per-call timeout; the streaming re-stream has no per-call deadline (only the
  pre-stream budget gate).  ``_StreamingDelivery.recall`` ignores ``remaining``.
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, ClassVar

from dataknobs_llm import LLMStreamResponse

if TYPE_CHECKING:
    from ..reasoning.base import StageCallLike
    from .base import DynaBot
    from .turn import TurnState

logger = logging.getLogger(__name__)


def _record_stream_chunk(turn: TurnState, chunk: LLMStreamResponse, provider: Any) -> None:
    """Record a streamed chunk on the turn: its text, and its usage and model.

    Every streamed reply the bot delivers is recorded here, whichever path
    produced it, so the turn's content and accounting are built one way.
    """
    turn.stream_chunks.append(chunk.delta)
    if chunk.is_final or chunk.usage:
        turn.populate_from_final_stream_chunk(chunk, provider)


def _hold_back_tool_calls(
    chunk: LLMStreamResponse, *, has_tools: bool
) -> tuple[LLMStreamResponse, list[Any] | None]:
    """Split a streamed chunk into the chunk to yield and the calls it carries.

    A chunk carrying tool calls the bot will run is yielded with
    ``is_final=False``, since the reply continues after the tools run, and
    its calls are returned for the loop to execute.  Any other chunk is
    yielded as it came, with no calls.

    Args:
        chunk: The chunk as the model streamed it.
        has_tools: Whether the bot has tools to run the calls with.

    Returns:
        ``(chunk_to_yield, tool_calls)``; ``tool_calls`` is ``None`` when
        the chunk carries none the bot will run.
    """
    if chunk.tool_calls and has_tools:
        held = LLMStreamResponse(
            delta=chunk.delta,
            is_final=False,
            usage=chunk.usage,
            model=chunk.model,
        )
        return held, chunk.tool_calls
    return chunk, None


class _ToolLoopDelivery(ABC):
    """The per-mode seam driven by ``DynaBot._run_monolithic_tool_loop``.

    Subclasses supply the mode-specific warning strings (verbatim copies of the
    historical per-mode messages so log output is unchanged) and the divergent
    per-iteration behavior.  Everything else — the cap loop, the wall-clock
    guard, ``_execute_tools``, the budget gate, and the cap-hit warning — lives
    in the shared core.
    """

    #: Emitted when the wall-clock timeout trips before an iteration's work.
    MSG_TIMEOUT: str
    #: Emitted when the remaining budget is exhausted before the LLM re-call.
    MSG_BUDGET: str
    #: Emitted when the iteration cap is reached with pending tool_calls.
    MSG_CAP: str

    #: Buffered sets this ``True`` when its re-call exceeds the per-call
    #: deadline, signalling the core to break; streaming never sets it.
    broke: bool = False

    #: The keywords of the call whose tool calls are being run, when they
    #: are fixed for the whole loop (a bot-level reply).
    _recall_base: dict[str, Any]

    #: The stage reply whose calls are being run, when the loop runs inside
    #: one; its keywords and prompt are then read afresh for each re-call.
    _call: StageCallLike | None = None

    def recall_kwargs(self) -> dict[str, Any]:
        """The keywords of the next re-call.

        Inside a stage reply, the reply's own keywords with its prompt
        rendered again, so what a tool changed is in the prompt the model
        sees next. Otherwise the keywords the loop was given.
        """
        if self._call is None:
            return dict(self._recall_base)
        return {
            **self._call.call_kwargs(),
            "system_prompt_override": self._call.refresh_prompt(),
        }

    def tool_context(self) -> dict[str, Any] | None:
        """Extra context the pending calls are executed with, if any."""
        if self._call is None:
            return None
        return self._call.tool_context() or None

    def offered_tool_names(self) -> frozenset[str] | None:
        """The names of the tools the pending calls may run.

        Inside a stage reply, the tools that reply offered the model: a
        model can name a registered tool it was not offered, and that call
        is answered as not offered rather than run. ``None`` for a
        bot-level reply, which offers every registered tool.
        """
        if self._call is None:
            return None
        return frozenset(
            name for tool in self._call.tools or () if (name := getattr(tool, "name", None))
        )

    #: The per-mode warning strings every concrete delivery must supply.
    _REQUIRED_MESSAGES: ClassVar[tuple[str, ...]] = (
        "MSG_TIMEOUT",
        "MSG_BUDGET",
        "MSG_CAP",
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        # Fail at subclass-*definition* time — not only at the first
        # ``logger.warning`` that reaches for a message — if a concrete
        # delivery omits one of the mandatory warning-string constants.
        super().__init_subclass__(**kwargs)
        missing = [
            name
            for name in _ToolLoopDelivery._REQUIRED_MESSAGES
            if not isinstance(getattr(cls, name, None), str)
        ]
        if missing:
            raise TypeError(
                f"{cls.__name__} must define class-level message strings: {', '.join(missing)}"
            )

    @abstractmethod
    def has_pending(self) -> bool:
        """Whether there are pending tool_calls to execute this iteration."""

    @abstractmethod
    def pending_calls(self) -> list[Any]:
        """The pending tool_calls to hand to ``_execute_tools``.

        Empty when nothing is pending -- never ``None``, and never raising.
        ``_execute_tools`` takes a list, and the ``| None`` this used to
        declare had no caller that could act on it: the loop asks
        ``has_pending()`` first and every implementation answered that one
        without raising, so the optional half of the return type described a
        value the buffered mode would have thrown rather than produced.
        """

    @abstractmethod
    def accumulate_usage(self, turn: TurnState) -> None:
        """Fold the just-completed round's token usage into ``turn``."""

    def clear_pending_after_execute(self) -> None:
        """Clear pending *before* the budget gate.

        Default is a no-op (buffered — pending is reassigned by ``recall``).
        Streaming overrides this to ``None`` its pending so a budget-break
        flags no orphan.
        """
        return

    @abstractmethod
    async def recall(
        self, turn: TurnState, remaining: float
    ) -> AsyncIterator[LLMStreamResponse] | None:
        """Re-invoke the LLM after tools ran.

        Returns an async iterator of chunks to yield through (streaming), or
        ``None`` when the re-call produced nothing to yield (buffered, whose
        ``complete`` result is captured on the delivery instead).
        """


class _BufferedDelivery(_ToolLoopDelivery):
    """Buffered (``chat``) delivery — one ``complete`` per re-call, deadlined."""

    MSG_TIMEOUT = "Tool execution loop exceeded wall-clock timeout (%.1fs)"
    MSG_BUDGET = "Tool loop budget exhausted before LLM re-call (%.1fs budget)"
    MSG_CAP = "Tool execution loop reached max iterations (%d) with pending tool_calls"
    MSG_RECALL_TIMEOUT = (
        "LLM re-call exceeded remaining tool loop budget (%.1fs remaining of %.1fs)"
    )

    def __init__(
        self,
        response: Any,
        *,
        recall_kwargs: dict[str, Any] | None = None,
        call: StageCallLike | None = None,
        turn_timeout: float,
    ) -> None:
        self.response = response
        self._recall_base = recall_kwargs or {}
        self._call = call
        self._turn_timeout = turn_timeout

    def has_pending(self) -> bool:
        return bool(getattr(self.response, "tool_calls", None))

    def pending_calls(self) -> list[Any]:
        # ``getattr`` with a default, matching ``has_pending`` above: a
        # response object without the attribute has no pending calls, which
        # is not the same thing as being an error to ask.
        calls: list[Any] | None = getattr(self.response, "tool_calls", None)
        return calls or []

    def accumulate_usage(self, turn: TurnState) -> None:
        turn.accumulate_usage(self.response)

    async def recall(
        self, turn: TurnState, remaining: float
    ) -> AsyncIterator[LLMStreamResponse] | None:
        try:
            self.response = await asyncio.wait_for(
                turn.manager.complete(**self.recall_kwargs()),
                timeout=remaining,
            )
        except TimeoutError:
            logger.warning(
                self.MSG_RECALL_TIMEOUT,
                remaining,
                self._turn_timeout,
                extra={
                    "conversation_id": getattr(turn.manager, "conversation_id", None),
                },
            )
            self.broke = True
        return None


class _StreamingDelivery(_ToolLoopDelivery):
    """Streaming (``stream_chat``) delivery — chunks re-streamed through."""

    MSG_TIMEOUT = "Streaming tool execution loop exceeded wall-clock timeout (%.1fs)"
    MSG_BUDGET = "Streaming tool loop budget exhausted before LLM re-stream (%.1fs budget)"
    MSG_CAP = "Streaming tool execution loop reached max iterations (%d) with pending tool_calls"

    def __init__(
        self,
        pending: list[Any] | None,
        *,
        provider: Any,
        has_tools: bool,
        recall_kwargs: dict[str, Any] | None = None,
        call: StageCallLike | None = None,
        record: bool = True,
    ) -> None:
        self.pending = pending
        self._provider = provider
        # ``has_tools`` snapshots ``bool(bot.tool_registry)`` at construction.
        # The tool registry is turn-stable (never mutated mid-turn), so this
        # is equivalent to the historical live ``self.tool_registry`` read in
        # the inline re-stream.
        self._has_tools = has_tools
        self._recall_base = recall_kwargs or {}
        self._call = call
        # ``False`` when whoever consumes the stream records each chunk on
        # the turn already: a stage reply streams out through the bot's
        # phased branch, which records it, so recording here would count
        # every re-streamed chunk twice.
        self._record = record

    def has_pending(self) -> bool:
        return bool(self.pending)

    def pending_calls(self) -> list[Any]:
        return self.pending or []

    def accumulate_usage(self, turn: TurnState) -> None:
        turn.accumulate_usage_from_stream()

    def clear_pending_after_execute(self) -> None:
        self.pending = None

    async def recall(
        self, turn: TurnState, remaining: float
    ) -> AsyncIterator[LLMStreamResponse] | None:
        # ``remaining`` is intentionally unused: the streaming re-stream has no
        # per-call deadline, only the pre-stream budget gate in the core.
        return self._restream(turn)

    async def _restream(self, turn: TurnState) -> AsyncIterator[LLMStreamResponse]:
        async for chunk in turn.manager.stream_complete(**self.recall_kwargs()):
            if self._record:
                _record_stream_chunk(turn, chunk, self._provider)
            out, calls = _hold_back_tool_calls(chunk, has_tools=self._has_tools)
            if calls:
                self.pending = calls
            yield out


class _TurnToolRunner:
    """Runs a stage reply's tool calls with the bot's loop, for one turn.

    The :class:`~dataknobs_bots.reasoning.base.ToolCallRunner` the bot
    hands a phased strategy. It drives the same
    ``DynaBot._run_monolithic_tool_loop`` as a non-phased reply, with the
    same deliveries, so the cap, the time budget and the re-call are the
    bot's. What differs is where the keywords come from: the stage reply
    (``call``), read afresh for each re-call, with its tool context.

    The turn is marked as leaving a call pending for as long as the loop
    runs, and the mark is lifted only when it ends with every call
    answered. A loop that stops with calls still pending (cap, timeout,
    budget) leaves it, and so does one cancelled from outside, by the
    deadline the bot holds the turn's finalize to, while a tool runs after
    its call is in history. Either way the turn's finalize pairs the call.

    The loop runs to the turn's :attr:`~TurnState.tool_loop_deadline` when
    there is one, so it stops when the turn's budget does.
    """

    def __init__(self, bot: DynaBot, turn: TurnState) -> None:
        self._bot = bot
        self._turn = turn

    async def run_calls(self, response: Any, call: StageCallLike) -> Any:
        delivery = _BufferedDelivery(
            response,
            call=call,
            turn_timeout=self._bot._tool_loop_timeout,
        )
        already_pending = self._turn.tool_loop_left_pending_call
        self._turn.tool_loop_left_pending_call = True
        async for _chunk in self._bot._run_monolithic_tool_loop(self._turn, delivery):
            pass  # buffered mode yields nothing
        self._turn.tool_loop_left_pending_call = already_pending or delivery.has_pending()
        return delivery.response

    async def stream_calls(
        self, chunks: AsyncIterator[Any], call: StageCallLike
    ) -> AsyncIterator[Any]:
        has_tools = bool(self._bot.tool_registry)
        delivery = _StreamingDelivery(
            None,
            provider=self._bot.llm,
            has_tools=has_tools,
            call=call,
            record=False,
        )
        async for chunk in chunks:
            out, calls = _hold_back_tool_calls(chunk, has_tools=has_tools)
            if calls:
                delivery.pending = calls
            yield out
        already_pending = self._turn.tool_loop_left_pending_call
        self._turn.tool_loop_left_pending_call = True
        async for chunk in self._bot._run_monolithic_tool_loop(self._turn, delivery):
            yield chunk
        self._turn.tool_loop_left_pending_call = already_pending or delivery.has_pending()
