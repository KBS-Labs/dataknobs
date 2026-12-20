# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Typed configuration dataclasses for the memory backends.

Each concrete memory backend documents a small set of configuration keys.
These :class:`~dataknobs_common.structured_config.StructuredConfig`
subclasses capture those keys with defaults so the backend factories can
project a raw config dict onto a typed, validated, round-trippable object
before constructing the concrete memory instance. Each refuses a key it does
not read: ``allowed_destinations`` misspelt, or set where no embedder or LLM
reads it, would otherwise be no limit at all.

The composite backend keeps its child specs as raw dicts — each child is
dispatched element-wise by its own ``type`` discriminator through the
backend registry, so discriminated selection stays in the registry layer
rather than being baked into the static field graph.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar, Literal

from dataknobs_common.structured_config import StructuredConfig
from dataknobs_llm import EmbeddingOverflow

from .base import HistoryRedaction


@dataclass(frozen=True)
class BufferMemoryConfig(StructuredConfig):
    """Configuration for :class:`~dataknobs_bots.memory.buffer.BufferMemory`.

    Attributes:
        max_messages: Maximum number of messages retained in the FIFO buffer.
        history_redactions: Read-time redaction patterns applied to
            assistant-role messages when ``get_context`` is called. Default
            empty (passthrough). See :class:`HistoryRedaction` for the
            shape and the read-time / assistant-only semantics.
    """

    _UNKNOWN_KEYS: ClassVar[Literal["ignore", "raise"]] = "raise"

    max_messages: int = 10
    history_redactions: list[HistoryRedaction] = field(default_factory=list)


@dataclass(frozen=True)
class SummaryMemoryConfig(StructuredConfig):
    """Configuration for :class:`~dataknobs_bots.memory.summary.SummaryMemory`.

    Attributes:
        recent_window: Number of recent messages kept verbatim before the
            oldest are compressed into the running summary.
        summary_prompt: Optional custom summarization prompt template.
        llm: Optional dedicated LLM-provider config. When present, a
            dedicated provider is built and its lifecycle owned by the
            memory; when absent, the injected fallback provider (the bot's
            main LLM) is used. Kept as a raw mapping — LLM-provider config
            is owned by ``dataknobs-llm``.
        history_redactions: Read-time redaction patterns applied to
            assistant-role messages in the recent buffer when
            ``get_context`` is called, AND to the oldest messages BEFORE
            they are formatted into the summarizer prompt in
            ``_summarize_oldest`` — so the running summary cannot carry
            forward redacted tokens. Default empty (passthrough). The
            running summary header (system-role) is itself NOT redacted
            by the default ``redact_roles`` because the redaction
            already ran on its source content. See
            :class:`HistoryRedaction` for the shape and the read-time /
            assistant-only semantics.
    """

    _UNKNOWN_KEYS: ClassVar[Literal["ignore", "raise"]] = "raise"

    recent_window: int = 10
    summary_prompt: str | None = None
    llm: dict[str, Any] | None = None
    history_redactions: list[HistoryRedaction] = field(default_factory=list)

    # The ``llm`` section is dispatched by ``provider`` in the LLM provider
    # registry; binding it here lets ``validate()`` dry-run-build the
    # ``LLMConfig`` and catch an unknown provider / bad field at config-lint
    # time. The binding name is a string — ``dataknobs-llm`` registers the
    # ``llm`` resolver eagerly on import, so no LLM config type is imported.
    _polymorphic_fields: ClassVar[Mapping[str, str]] = {"llm": "llm"}


@dataclass(frozen=True)
class VectorMemoryConfig(StructuredConfig):
    """Configuration for :class:`~dataknobs_bots.memory.vector.VectorMemory`.

    Attributes:
        backend: Vector-store backend key (``memory``, ``faiss``, …).
        dimension: Vector-store width (singular). Distinct from
            ``dimensions`` below, which is forwarded to the embedder.
            ``None`` means the config named no width, which the store
            then declares nothing for --- see the note on the field.
        collection: Optional collection/index name for the store.
        persist_path: Optional persistence path for the store.
        store_params: Extra keyword arguments merged into the
            vector-store factory call.
        embedding: Nested embedding-provider config (preferred). Kept as
            a raw mapping — embedder config is owned by ``dataknobs-llm``.
        embedding_provider: Legacy flat embedding-provider key.
        embedding_model: Legacy flat embedding-model key.
        dimensions: Embedder dimension (plural). Forwarded to the
            embedding provider, NOT the vector store.
        api_base: Custom embedder endpoint, forwarded to the embedding
            provider as a legacy flat passthrough.
        api_key: Embedder credential, forwarded to the embedding provider
            as a legacy flat passthrough. Redacted from ``repr``.
        embedding_overflow: What the embedder does with an over-long text
            (``"refuse"``, the provider's default, or ``"truncate"``),
            forwarded to the embedding provider as a legacy flat passthrough.
            The provider validates it, and refuses by name a policy it cannot
            honour.
        allowed_destinations: The hosts the embedder may send text to,
            forwarded to the embedding provider as a legacy flat passthrough
            (see ``LLMConfig.allowed_destinations``). It limits the embedder
            only, not the vector store.
        max_results: Maximum number of similar messages returned.
        similarity_threshold: Minimum similarity score (0-1) for results.
        default_metadata: Metadata merged into every ``add_message``.
        default_filter: Filter merged into every ``get_context`` search.
        immutable_metadata_keys: Keys whose ``default_metadata`` values
            cannot be overridden by caller-supplied metadata.
        history_redactions: Read-time redaction patterns applied to
            assistant-role messages in the search-result rows when
            ``get_context`` is called. Default empty (passthrough).
            Redaction runs AFTER the similarity search, so stored vectors
            and vector-store rows are untouched and scoring is unaffected.
            See :class:`HistoryRedaction` for the shape and the
            read-time / assistant-only semantics.
    """

    # The nested ``embedding`` section is dispatched by ``provider`` in the LLM
    # provider registry; binding it lets ``validate()`` dry-run-build the
    # ``LLMConfig`` (an embedder config is an ``LLMConfig``) and catch an
    # unknown provider / bad field at config-lint time. The binding name is a
    # string — ``dataknobs-llm`` registers the ``"embedding"`` resolver eagerly
    # on import, so no LLM config type is imported here.
    #
    # Only the nested ``embedding`` dict is validated. The legacy flat
    # passthroughs (``embedding_provider`` / ``embedding_model`` / ``dimensions``
    # / ``api_base`` / ``api_key`` / ``embedding_overflow`` / ``allowed_destinations``) are
    # intentionally left unvalidated: legacy,
    # slated for removal, and without a ``provider`` discriminator to resolve on.
    _polymorphic_fields: ClassVar[Mapping[str, str]] = {"embedding": "embedding"}

    _UNKNOWN_KEYS: ClassVar[Literal["ignore", "raise"]] = "raise"
    _KEY_HINTS: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "base_url": "api_base",
            "endpoint": "api_base",
            "embedding_base_url": "api_base",
            "vector_store": "store_params",
        }
    )

    #: ``None`` means the config named no backend, which the factory
    #: reports. Spelling the default here instead sent every config that
    #: omitted the key to the factory as an explicit choice, so an
    #: unpersisted vector store -- one that loses every embedding on
    #: restart -- was indistinguishable from one that was asked for.
    backend: str | None = None
    #: ``None`` means the config named no width, for the same reason
    #: ``backend`` above is optional. A spelled default is indistinguishable
    #: from a consumer's choice once it leaves this dataclass, and this one
    #: leaves it twice: ``_ainit`` writes it into the store's config *and*
    #: hands it to ``build_embedding_config`` as ``store_dimensions``, whose
    #: whole contract is that it carries **the width the config gave the
    #: store**. Spelled 1536, that argument was never absent, so an embedder
    #: was told to emit a number nobody had typed --- silently for a provider
    #: that honours the request, and fatally for ``OllamaProvider``, whose
    #: ``embed`` refuses a stated width its model cannot produce. The other
    #: caller of that helper, ``RAGKnowledgeBase``, reads
    #: ``vector_store.get("dimensions")`` and so supplies only a width that
    #: was really stated; this is what makes the two agree on what "declared"
    #: means.
    dimension: int | None = None
    collection: str | None = None
    persist_path: str | None = None
    store_params: dict[str, Any] = field(default_factory=dict)
    embedding: dict[str, Any] | None = None
    embedding_provider: str | None = None
    embedding_model: str | None = None
    dimensions: int | None = None
    api_base: str | None = None
    api_key: str | None = None
    embedding_overflow: EmbeddingOverflow | None = None
    allowed_destinations: list[str] | None = None
    max_results: int = 5
    similarity_threshold: float = 0.7
    default_metadata: dict[str, Any] | None = None
    default_filter: dict[str, Any] | None = None
    immutable_metadata_keys: list[str] | None = None
    history_redactions: list[HistoryRedaction] = field(default_factory=list)

    # Redacted from ``repr`` by the StructuredConfig base. A secret nested
    # inside the raw ``embedding`` mapping (its ``api_key``) is also masked:
    # the base's repr descends into raw ``Mapping``/``list`` fields and masks
    # interior keys in its default sensitive-key set unioned with this set.
    _SENSITIVE_FIELDS: ClassVar[frozenset[str]] = frozenset({"api_key"})


@dataclass(frozen=True)
class CompositeMemoryConfig(StructuredConfig):
    """Configuration for :class:`~dataknobs_bots.memory.composite.CompositeMemory`.

    Attributes:
        strategies: Raw child memory specs. Each is dispatched element-wise
            by its own ``type`` discriminator through the backend registry,
            so this stays a list of raw dicts rather than typed per-strategy
            configs.
        primary_index: Index of the primary strategy in ``strategies``. The
            documented ``primary`` config key is accepted as an alias.

    Note:
        Read-time redaction is inherited from each strategy's own
        ``history_redactions``; ``CompositeMemoryConfig`` itself does not
        carry the field. ``CompositeMemory.get_context`` delegates to its
        children, so a child configured with ``history_redactions`` redacts
        on its own path.

        Per-child means: if children differ in their redaction policy,
        the same source message can appear twice in the composite output
        — once as a redacted row from a child that carries the patterns
        (dedup key ``(role, redacted_content)``), once as an
        un-redacted row from a child that does not (dedup key
        ``(role, original_content)``). The composite dedups on the
        post-redaction ``(role, content)`` tuple, so the two views land
        in different dedup buckets and both survive. If you want a
        single redacted view across children, configure
        ``history_redactions`` consistently on every child that might
        surface the affected content.
    """

    # Each ``strategies`` element is a raw memory spec dispatched by its own
    # ``type`` discriminator, so the ``"memory"`` resolver validates them
    # element-wise (the base's list-valued-section handling) under
    # ``CompositeMemoryConfig.from_dict(raw).validate()``.
    _polymorphic_fields: ClassVar[Mapping[str, str]] = {"strategies": "memory"}

    _UNKNOWN_KEYS: ClassVar[Literal["ignore", "raise"]] = "raise"

    strategies: list[dict[str, Any]] = field(default_factory=list)
    primary_index: int = 0

    @classmethod
    def _normalize_dict(cls, raw: dict[str, Any]) -> dict[str, Any]:
        """Accept the documented ``primary`` key as a ``primary_index`` alias.

        ``primary_index`` wins when both are present.
        """
        if "primary" in raw:
            primary = raw.pop("primary")
            raw.setdefault("primary_index", primary)
        return raw
