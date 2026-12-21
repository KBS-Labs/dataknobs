# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Testing utilities for dataknobs-data.

Deterministic vector draws, for this package's own tests and for consumers
testing their own ``VectorStore`` implementations against the same protocol,
plus :class:`HoldingStreamDatabase` for testing that a consumer of
``stream_read`` closes the read it opened, :class:`ScriptedSyncMemoryDatabase`
and :class:`ScriptedAsyncMemoryDatabase` for a memory database that records its
calls and fails where a test tells it to, and :func:`seed_elasticsearch_records`
for seeding a shared Elasticsearch corpus.

Every helper here builds its own ``numpy.random.Generator`` rather than reading
the process-global stream. That is what makes a draw safe to call from
anywhere: ``np.random.seed(...)`` mutates state shared by the whole process, so
one test that seeds it shifts every later unseeded draw in the session, and
outcomes start depending on which tests already ran.

Example:
    ```python
    from dataknobs_data.testing import vector, vectors

    stored = vectors(10, 128)      # ten vectors that differ, from one draw
    query = vector(128, seed=1)    # a distinct seed, so not row 0 of `stored`
    ```
"""

from __future__ import annotations

import collections
import contextlib
import functools
import hashlib
import inspect
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from dataknobs_common.callbacks import is_async_callable

from dataknobs_data.backends.memory import AsyncMemoryDatabase, SyncMemoryDatabase
from dataknobs_data.records import Record

if TYPE_CHECKING:
    from dataknobs_data.query import Query
    from dataknobs_data.streaming import StreamConfig
    from dataknobs_data.vector.embedding import TextEmbedder

__all__ = [
    "SCRIPTED_OPERATIONS",
    "DatabaseCall",
    "DeterministicEmbedder",
    "FaultError",
    "HoldingStreamDatabase",
    "InjectedFault",
    "ScriptedAsyncMemoryDatabase",
    "ScriptedSyncMemoryDatabase",
    "chroma_embedding_function",
    "seed_elasticsearch_records",
    "text_embedding",
    "vector",
    "vectors",
]

_T = TypeVar("_T")


def vectors(count: int, dim: int, seed: int = 0) -> np.ndarray:
    """Draw ``count`` deterministic ``dim``-dimensional float32 vectors.

    One generator per call, seeded explicitly, so a draw here cannot shift what
    any other test draws. Pass a distinct ``seed`` where a single test needs two
    sets that differ.

    This is also the helper to reach for when a test needs N vectors that differ
    from each other. Calling :func:`vector` once per loop iteration passes the
    same default seed every time and hands back N copies of one vector — which
    keeps most assertions green while removing the thing they were checking.
    Draw the whole set here and index into it instead.
    """
    return np.random.default_rng(seed).random((count, dim), dtype=np.float32)


def vector(dim: int, seed: int = 0) -> np.ndarray:
    """Draw one deterministic ``dim``-dimensional float32 vector."""
    # Bound to a name rather than returned directly: numpy types `ndarray`
    # indexing as `Any`, so returning the subscript straight out of a function
    # declared to return `ndarray` is a `no-any-return`. The draw stays defined
    # in terms of `vectors` so there is only one of them.
    row: np.ndarray = vectors(1, dim, seed)[0]
    return row


def text_embedding(text: str, dim: int = 384) -> np.ndarray:
    """Draw a ``dim``-dimensional vector deterministically derived from ``text``.

    The generator is built per call and seeded from the text, so
    ``same text -> same vector`` holds while nothing outside the call is
    affected.

    The seed is the sum of the first ten characters' code points, so it
    collides more readily than a hash would: two texts agreeing in their first
    ten characters share a vector, and so do two whose first ten characters are
    a permutation of each other. A test needing two embeddings that differ has
    to vary the text within that window by more than its ordering.
    """
    return np.random.default_rng(sum(ord(c) for c in text[:10])).random(dim)


@functools.cache
def _deterministic_embedding_function_class() -> Any:
    """The embedding-function class, built once and registered with chromadb.

    Defined here rather than inline in :func:`chroma_embedding_function`
    so that there is exactly one class object. A class statement inside
    that function ran on every call, so no two instances shared a type
    and chromadb saw a different embedding function each time it was
    handed one.

    The registration is what ``name`` and ``build_from_config`` below
    exist for: chromadb reconstructs a persisted collection's embedding
    function by looking its name up in ``known_embedding_functions``,
    and a name absent from that table cannot be reconstructed. It is
    applied once, here, because registering the same name twice is not
    the caching behaviour anyone wants.

    **It does not currently rescue a reopened persistent collection**,
    and the docstring says so rather than implying otherwise. Measured
    on chromadb 1.5.9: a ``PersistentClient`` collection created with
    this function and reopened through ``get_collection`` comes back
    holding ``DefaultEmbeddingFunction`` — silently, with no warning —
    whether or not the class is registered. So the reopen path falls
    back to the very model-downloading default this helper exists to
    avoid. A test that needs the guarantee must pass the embedding
    function explicitly on every open, which is what
    ``ChromaVectorStore.initialize`` does and why nothing in this repo
    is exposed. The registration stays because it is the correct
    declaration for a class carrying these methods, and because the
    fallback is chromadb's behaviour to change, not ours.

    Imported lazily, and cached, so this module stays importable without
    chromadb installed.
    """
    from chromadb.api.types import EmbeddingFunction
    from chromadb.utils.embedding_functions import register_embedding_function

    @register_embedding_function
    class _DeterministicEmbeddingFunction(EmbeddingFunction):
        """Text in, :func:`text_embedding` out."""

        def __init__(self, dim: int) -> None:
            self._dim = dim

        # ``input`` shadows the builtin because chromadb's protocol names
        # the parameter that way; the signature is theirs, not ours.
        def __call__(self, input: Any) -> Any:
            return [text_embedding(text, self._dim).tolist() for text in input]

        @staticmethod
        def name() -> str:
            return "dataknobs-deterministic"

        def get_config(self) -> dict[str, Any]:
            return {"dim": self._dim}

        @staticmethod
        def build_from_config(config: dict[str, Any]) -> Any:
            return _DeterministicEmbeddingFunction(config["dim"])

    return _DeterministicEmbeddingFunction


def chroma_embedding_function(dim: int = 8) -> Any:
    """A chromadb embedding function that embeds without downloading a model.

    A ``ChromaVectorStore`` built with no ``embedding_function`` falls
    through to chromadb's default, which fetches ~166 MB of ONNX weights
    on first use and caches them under ``~/.cache/chroma``. That makes a
    test suite pass on a developer machine whose cache is warm and
    *fail* — not skip — on a cold runner, because the download is not
    something a ``skipif`` can see coming.

    Pass this instead wherever a test exercises a document path
    (``add_documents``, ``search_documents``), which are the only paths
    that embed text rather than accepting vectors outright. Embeddings
    come from :func:`text_embedding`, so they are deterministic and
    inherit both of its properties. Texts agreeing in their first ten
    characters embed identically, so a test needing two distinct
    embeddings has to vary its texts inside that window. And every
    component is drawn from ``[0, 1)``, so any two embeddings are highly
    cosine-similar regardless of their texts — fine for asserting that a
    particular row came back, unusable for asserting a *ranking*.

    ``dim`` must match the store's configured ``dimensions``; being able
    to pick a small one is a side benefit, since nothing here needs 384.
    """
    return _deterministic_embedding_function_class()(dim)


class DeterministicEmbedder:
    """A :class:`~dataknobs_data.vector.embedding.TextEmbedder` with no model behind it.

    Same text in, same vector out, in every process and every run --- so a test
    can assert on a stored vector, and a second test can reproduce it without
    sharing state with the first.

    This is the sanctioned way to test an embedding-dependent path. The project
    prohibits mocks by default, and a ``MagicMock`` standing in for an embedder
    proves only that a method was called; this satisfies the real protocol, so
    the code under test runs its real path.

    It satisfies ``TextEmbedder`` structurally and does not import it at run
    time, which keeps this module free of the vector package's import cost.
    The claim is checked all the same --- see ``_satisfies_text_embedder``
    below, where the import is ``TYPE_CHECKING``-only and so costs nothing.
    A test that wants the check at run time can
    ``isinstance(embedder, TextEmbedder)``.

    Example:
        ```python
        embedder = DeterministicEmbedder(dimensions=8)
        [a, b] = await embedder.embed(["alpha", "beta"])
        assert a == (await embedder.embed(["alpha"]))[0]
        ```

    **Why this does not reuse :func:`text_embedding`.** That helper seeds from
    the sum of the first ten characters' code points and draws every component
    from ``[0, 1)``, and both properties are documented limitations of it: texts
    agreeing in their first ten characters --- or merely permuting them ---
    embed identically, and because every component is positive, *any* two of its
    vectors are highly cosine-similar whatever their texts. That is usable for
    asserting a particular row came back and unusable for asserting a ranking.
    A published embedder that a consumer will point at a resolver has to survive
    the ranking case, so this seeds from a full-text digest and draws from a
    symmetric distribution instead. ``text_embedding`` is unchanged; vectors
    already asserted against it stay valid.
    """

    def __init__(self, dimensions: int = 8, model_id: str = "deterministic") -> None:
        """Args:
        dimensions: Length of every vector returned. Small is fine and is
            the point --- nothing here needs 384.
        model_id: The identity reported as ``model_id``. Vary it to test a
            staleness or cache-invalidation path, where the whole question
            is what happens when this value changes.
        """
        if dimensions < 1:
            raise ValueError(f"dimensions must be at least 1, got {dimensions}")
        self._dimensions = dimensions
        self._model_id = model_id

    @property
    def dimensions(self) -> int:
        """Length of every vector :meth:`embed` returns."""
        return self._dimensions

    @property
    def model_id(self) -> str:
        """Stable identity, so a staleness key derived from it is stable too."""
        return self._model_id

    def _vector(self, text: str) -> list[float]:
        """One unit vector, derived from *text* and this embedder's identity.

        The seed is a SHA-256 digest of both, so two embedders with different
        ``model_id`` put the same text in different places --- which is what
        makes this usable for testing that a model swap invalidates rather
        than silently serving the older model's vectors.

        Drawn from a standard normal and normalized to unit length, so cosine
        similarity means something: identical texts give exactly ``1.0`` and
        unrelated ones concentrate near ``0`` rather than near ``1``.
        """
        digest = hashlib.sha256(f"{self._model_id}\x00{text}".encode()).digest()
        seed = int.from_bytes(digest[:8], "big")
        drawn = np.random.default_rng(seed).standard_normal(self._dimensions)
        norm = float(np.linalg.norm(drawn))
        # A standard normal draw is zero only with probability zero, but the
        # guard costs nothing and a ZeroDivisionError inside a test double is
        # a bad way to learn that.
        if norm == 0.0:
            drawn = np.ones(self._dimensions)
            norm = float(np.linalg.norm(drawn))
        return [float(x) for x in drawn / norm]

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed every text, in order. An empty batch returns an empty list."""
        return [self._vector(text) for text in texts]


if TYPE_CHECKING:

    def _satisfies_text_embedder(embedder: DeterministicEmbedder) -> TextEmbedder:
        """The one implementation whose whole purpose is to stand in for others.

        A test double that has drifted from the protocol tests the drift: every
        suite using it keeps passing while the production implementations it
        stands in for are held to something else.
        """
        return embedder


class HoldingStreamDatabase(AsyncMemoryDatabase):
    """An ``AsyncDatabase`` whose ``stream_read`` holds something across its yields.

    Two shipped backends do. ``AsyncPostgresDatabase.stream_read`` yields from
    inside an acquired pool connection and an open ``conn.transaction()``, and
    ``AsyncElasticsearchDatabase.stream_read`` from inside a scroll cleared in
    a ``finally``. Neither releases until the generator is **closed**, so a
    consumer that walks away --- a ``break``, a raise, an early return ---
    holds the connection until the interpreter finalizes the generator, on a
    later turn of the loop, unordered against whatever the consumer does next.

    Neither of those backends can stand in for itself in a unit test, and no
    other can stand in for them: a memory backend holds nothing, so against one
    the defect and the fix measure the same. This is the construct that makes
    the difference visible --- :attr:`held` is ``1`` while a read is open and
    ``0`` once it is closed, so a test asserts ``held == 0`` at the point the
    consumer finished rather than eventually.

    Not a mock. One real async generator with one real acquire/release pair,
    on a real ``AsyncDatabase``, which is the property under test.

    **Filters are not applied**, so every row reaches the consumer. That is
    deliberate: what is being measured is whether the consumer closed the read
    it opened, and a narrowing that emptied the read would let the assertion
    pass without the consumer having done anything. ``limit`` *is* applied,
    because a bounded read is the case where a caller most expects the
    generator to have finished on its own --- and it has not, which is the
    point.

    Attributes:
        rows: What each read yields, in order, one ``Record`` per mapping.
        held: How many reads are open right now. ``0`` at rest.
        opens: How many reads have been started, ever. A consumer issuing two
            reads where one was expected shows up here.

    Example:
        ```python
        walked_away = HoldingStreamDatabase([{"id": "a"}, {"id": "b"}])
        async for _record in walked_away.stream_read():
            break
        assert walked_away.held == 1  # the read is suspended, holding

        closed = HoldingStreamDatabase([{"id": "a"}, {"id": "b"}])
        async with aclosing_iter(closed.stream_read()) as records:
            async for _record in records:
                break
        assert closed.held == 0  # the close reached it
        ```
    """

    def __init__(self, rows: Sequence[Mapping[str, Any]] = ()) -> None:
        """Build a database whose reads yield *rows*."""
        super().__init__()
        self.rows: list[dict[str, Any]] = [dict(row) for row in rows]
        self.held = 0
        self.opens = 0

    async def stream_read(
        self, query: Query | None = None, config: StreamConfig | None = None
    ) -> AsyncIterator[Record]:
        """Yield :attr:`rows`, holding a notional resource until the close."""
        self.held += 1
        self.opens += 1
        try:
            bound = None if query is None else query.limit_value
            for index, row in enumerate(self.rows):
                if bound is not None and index >= bound:
                    return
                yield Record(data=dict(row))
        finally:
            self.held -= 1


SCRIPTED_OPERATIONS: frozenset[str] = frozenset(
    {
        "connect", "close",
        "create", "read", "update", "delete", "upsert", "exists", "get_version",
        "search", "count", "all", "clear",
        "create_batch", "read_batch", "update_batch", "upsert_batch", "delete_batch",
        "stream_read", "stream_write",
    }
)  # fmt: skip
"""The operations a scripted memory database records, and can be told to fail.

The record surface and the lifecycle. The vector surface is not among them.
"""

#: The operations that carry records, and so the ones a fault's ``where`` can match.
_RECORD_OPERATIONS: dict[str, Callable[[Mapping[str, Any]], list[Record]]] = {
    "create": lambda arguments: [arguments["record"]],
    "update": lambda arguments: [arguments["record"]],
    "upsert": lambda arguments: [
        value
        for value in (arguments.get("id_or_record"), arguments.get("record"))
        if isinstance(value, Record)
    ],
    "create_batch": lambda arguments: list(arguments["records"]),
    "upsert_batch": lambda arguments: list(arguments["records"]),
    "update_batch": lambda arguments: [record for _, record in arguments["updates"]],
}


@dataclass
class DatabaseCall:
    """One call a scripted memory database received.

    Compared field by field, so a test can assert the call it expected. Not
    hashable: its arguments are the caller's own objects, which need not be.

    Attributes:
        operation: The method called, such as ``"create_batch"``.
        arguments: The arguments it was called with, by parameter name, as
            the caller passed them; a parameter left to its default is absent.
            The values are the caller's own objects, not copies, so a list
            the caller changes afterwards reads changed here too.
    """

    operation: str
    arguments: Mapping[str, Any]


FaultError = BaseException | type[BaseException] | Callable[[DatabaseCall], BaseException]
"""What a fault raises: an exception, an exception class, or a factory taking the call."""


@dataclass(eq=False)
class InjectedFault:
    """A failure a scripted memory database was told to raise.

    Returned by :meth:`ScriptedSyncMemoryDatabase.fail_on`; the database's
    twin returns the same type.

    Attributes:
        operation: The operation that fails.
        calls: Which calls to ``operation`` fail, counting from 1, or ``None``
            for every call.
        where: Which records fail, or ``None`` for any record.
        when: Which calls fail, judged on the whole call, or ``None`` for any.
        fired: How many times this fault has raised.
    """

    operation: str
    error: FaultError
    calls: frozenset[int] | None
    where: Callable[[Record], bool] | None
    when: Callable[[DatabaseCall], bool] | None
    fired: int = 0
    _faults: list[InjectedFault] = field(default_factory=list, repr=False)

    @property
    def active(self) -> bool:
        """Whether the fault is still set, so that a matching call raises."""
        return self in self._faults

    def clear(self) -> None:
        """Stop raising, so the operation succeeds from the next call on."""
        if self in self._faults:
            self._faults.remove(self)

    def _matches(self, nth: int, call: DatabaseCall) -> bool:
        if self.calls is not None and nth not in self.calls:
            return False
        if self.when is not None and not self.when(call):
            return False
        if self.where is None:
            return True
        return any(
            self.where(record) for record in _RECORD_OPERATIONS[self.operation](call.arguments)
        )

    def _raise(self, call: DatabaseCall) -> None:
        self.fired += 1
        error = self.error
        if isinstance(error, BaseException):
            raise error
        if isinstance(error, type):
            raise error(f"{call.operation} failed: injected fault")
        raised = error(call)
        if not isinstance(raised, BaseException):
            raise TypeError(
                f"the error factory for {call.operation} returned {raised!r}, not an exception"
            )
        raise raised


class _ScriptedDatabase:
    """What both scripted memory databases share: the call log and the faults."""

    calls: list[DatabaseCall]
    _faults: list[InjectedFault]
    _received: collections.Counter[str]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Before the backend's own construction, which may call an operation.
        self.calls = []
        self._faults = []
        # Kept apart from the log, so a test clearing the log to count afresh
        # does not renumber the calls a fault is waiting for.
        self._received = collections.Counter()
        super().__init__(*args, **kwargs)

    def calls_to(self, operation: str) -> list[DatabaseCall]:
        """The calls to ``operation``, in the order they arrived."""
        _check_operation(operation)
        return [call for call in self.calls if call.operation == operation]

    def fail_on(
        self,
        operation: str,
        error: FaultError,
        *,
        calls: int | Iterable[int] | None = None,
        where: Callable[[Record], bool] | None = None,
        when: Callable[[DatabaseCall], bool] | None = None,
    ) -> InjectedFault:
        """Make ``operation`` raise ``error`` before it does anything.

        Args:
            operation: One of :data:`SCRIPTED_OPERATIONS`.
            error: What to raise. An exception is raised as it is, the same
                instance each time. An exception class is raised with a message
                naming the operation. Anything else is called with the
                :class:`DatabaseCall` and must return the exception to raise.
            calls: Which calls to ``operation`` fail, counting from 1 and
                counting every call to it since the database was made,
                whether or not ``where`` matches; clearing :attr:`calls`
                does not renumber them.
                ``None``, the default, fails every call.
            where: Fail only a call carrying a record this returns true for;
                for a batch, a call carrying any such record. Only for an
                operation that carries records: ``create``, ``update``,
                ``upsert``, ``create_batch``, ``update_batch`` and
                ``upsert_batch``.
            when: Fail only a call this returns true for, given the
                :class:`DatabaseCall`; for what ``where`` cannot see, such as
                the ``id`` passed to ``update`` or ``read``.

            A call fails when every one of ``calls``, ``where`` and ``when``
            that was given holds for it.

        Returns:
            The fault; :meth:`InjectedFault.clear` lets the operation succeed
            again.

        Raises:
            ValueError: For an operation that is not scripted, a call number
                below 1, or ``where`` on an operation that carries no record.
            TypeError: For an ``error`` that is a class but not an exception.
        """
        _check_operation(operation)
        if where is not None and operation not in _RECORD_OPERATIONS:
            raise ValueError(
                f"{operation} carries no record for `where` to match; "
                f"it can match {sorted(_RECORD_OPERATIONS)}"
            )
        if isinstance(error, type) and not issubclass(error, BaseException):
            raise TypeError(f"{error!r} is a class but not an exception")
        numbers = None if calls is None else frozenset([calls] if isinstance(calls, int) else calls)
        if numbers is not None and any(number < 1 for number in numbers):
            raise ValueError(f"calls count from 1; got {sorted(numbers)}")
        fault = InjectedFault(operation, error, numbers, where, when, _faults=self._faults)
        self._faults.append(fault)
        return fault

    def _enter(
        self,
        operation: str,
        signature: inspect.Signature,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        """Record the call, then raise the first fault set on it that matches."""
        bound = signature.bind(self, *args, **kwargs).arguments
        call = DatabaseCall(operation, dict(list(bound.items())[1:]))
        self.calls.append(call)
        self._received[operation] += 1
        nth = self._received[operation]
        for fault in self._faults:
            if fault.operation == operation and fault._matches(nth, call):
                fault._raise(call)


def _check_operation(operation: str) -> None:
    if operation not in SCRIPTED_OPERATIONS:
        raise ValueError(
            f"{operation!r} is not scripted; scripted are {sorted(SCRIPTED_OPERATIONS)}"
        )


def _scripted(operation: str, body: Callable[..., Any]) -> Callable[..., Any]:
    """``body``, recording each call and raising a matching fault before it runs.

    Keeps ``body``'s flavour. A generator is entered on its first step, as a
    backend's own read fails when it is first iterated, and is closed when its
    consumer closes the wrapper.
    """
    signature = inspect.signature(body)

    if inspect.isasyncgenfunction(body):

        @functools.wraps(body)
        async def scripted_async_gen(self: _ScriptedDatabase, *args: Any, **kwargs: Any) -> Any:
            self._enter(operation, signature, args, kwargs)
            async with contextlib.aclosing(body(self, *args, **kwargs)) as inner:
                async for item in inner:
                    yield item

        return scripted_async_gen

    if is_async_callable(body):

        @functools.wraps(body)
        async def scripted_async(self: _ScriptedDatabase, *args: Any, **kwargs: Any) -> Any:
            self._enter(operation, signature, args, kwargs)
            return await body(self, *args, **kwargs)

        return scripted_async

    if inspect.isgeneratorfunction(body):

        @functools.wraps(body)
        def scripted_gen(self: _ScriptedDatabase, *args: Any, **kwargs: Any) -> Any:
            self._enter(operation, signature, args, kwargs)
            return (yield from body(self, *args, **kwargs))

        return scripted_gen

    @functools.wraps(body)
    def scripted(self: _ScriptedDatabase, *args: Any, **kwargs: Any) -> Any:
        self._enter(operation, signature, args, kwargs)
        return body(self, *args, **kwargs)

    return scripted


def _script_operations(cls: type[_T]) -> type[_T]:
    """Wrap each of :data:`SCRIPTED_OPERATIONS` that ``cls`` inherits.

    Installed after the class is made, so the operation gate does not wrap the
    wrappers; each calls the inherited body, which asks the gate itself.
    """
    for operation in sorted(SCRIPTED_OPERATIONS):
        setattr(cls, operation, _scripted(operation, getattr(cls, operation)))
    return cls


@_script_operations
class ScriptedSyncMemoryDatabase(_ScriptedDatabase, SyncMemoryDatabase):
    """A ``SyncMemoryDatabase`` that records its calls and fails where it is told to.

    For a test of what a caller does when its database fails, or of what it
    asked the database to do. Not a mock: every call that is not told to fail
    runs the memory backend's own code, and what it stored is really stored.

    A fault raises before the operation does anything, so a refused write
    writes nothing. Every call is recorded, failed or not, in
    :attr:`calls`, including the calls the database makes to itself: the
    memory ``stream_read`` given a query calls ``search``, ``all`` calls
    ``search``, and ``update_batch`` calls ``update`` per record, so a fault
    on ``search`` reaches the first two.

    The operations are wrapped on this class. A subclass that overrides one
    replaces the wrapper, so its override is not recorded or scripted unless
    it calls ``super()``. The log and the call counts take no lock: drive one
    instance from one thread, or from one event loop.

    Attributes:
        calls: Every call received, in order, as :class:`DatabaseCall`.

    Example:
        ```python
        db = ScriptedSyncMemoryDatabase()
        db.fail_on("create_batch", ValueError("batch refused"), calls=1)
        db.fail_on("create", ValueError("refused"), where=lambda r: r.get_value("n") == 2)

        # the first batch fails; a caller falling back to one row at a time
        # stores every row but the one with n == 2
        ...
        assert len(db.calls_to("create_batch")) == 1
        ```
    """


@_script_operations
class ScriptedAsyncMemoryDatabase(_ScriptedDatabase, AsyncMemoryDatabase):
    """The async twin of :class:`ScriptedSyncMemoryDatabase`.

    The same faults and the same call log, over ``AsyncMemoryDatabase``.
    ``fail_on`` and ``calls_to`` are synchronous on both, because neither
    waits on anything.
    """


def seed_elasticsearch_records(
    records: Iterable[Record], **config: Any
) -> Callable[[dict[str, Any]], None]:
    """A seed for ``make_elasticsearch_corpus`` that writes ``records`` in one batch.

    ``make_elasticsearch_corpus`` (from ``dataknobs-common``'s pytest plugin)
    seeds an index once and shares it between the tests that only read it. It
    takes the seed as a callable, because ``dataknobs-common`` cannot import a
    backend; this builds the usual one:

        RECORDS = [Record({"n": n}, id=f"r{n}") for n in range(25)]

        @pytest.fixture
        def records_config(make_elasticsearch_corpus):
            return make_elasticsearch_corpus(
                "test_records_", seed_elasticsearch_records(RECORDS)
            )

    The seed opens a :class:`~dataknobs_data.backends.elasticsearch.SyncElasticsearchDatabase`
    on the corpus config, so the index gets the backend's own mapping exactly
    as a test that created it through the backend would, writes every record
    with ``create_batch`` (one bulk request rather than one request and refresh
    per record), and closes it. A record's ``id`` is kept, and minted where
    absent.

    The seed is synchronous, so called from an async fixture it blocks that
    test's event loop for the bulk write. That loop is built for the one test
    and torn down after it, so nothing else on it waits.

    Args:
        records: The records to write. Read once, when this is called, so a
            generator is fine.
        **config: Backend configuration laid over the corpus config, such as
            ``mappings`` or ``settings`` for the index the backend creates.

    Returns:
        ``seed(config)``, to pass to ``make_elasticsearch_corpus``.
    """
    batch = list(records)

    def seed(corpus_config: dict[str, Any]) -> None:
        from dataknobs_data.backends.elasticsearch import SyncElasticsearchDatabase

        db = SyncElasticsearchDatabase({**corpus_config, **config})
        db.connect()
        try:
            db.create_batch(batch)
        finally:
            db.close()

    return seed
