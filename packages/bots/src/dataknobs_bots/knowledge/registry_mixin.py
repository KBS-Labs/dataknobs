# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Mixin for adding auto-ingestion to registry managers."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from dataknobs_bots.knowledge.service import (
        EnsureIngestionResult,
        KnowledgeIngestionService,
    )

logger = logging.getLogger(__name__)


class AutoIngestionMixin:
    """Mixin that adds auto-ingestion capability to registry managers.

    This mixin provides the `_ensure_knowledge_base_ingested()` method that
    can be called during bot registration to automatically populate knowledge
    bases from configured document paths.

    Requires the class to have:
    - _auto_ingest: bool attribute
    - _ingestion_service: KnowledgeIngestionService attribute

    Usage:
        ```python
        from dataknobs_bots.registry import CachingRegistryManager, InMemoryBackend
        from dataknobs_bots.knowledge import (
            AutoIngestionMixin,
            get_ingestion_service,
        )

        class MyBotManager(CachingRegistryManager[MyBot], AutoIngestionMixin):
            def __init__(self, auto_ingest: bool = False, **kwargs):
                super().__init__(**kwargs)
                self._auto_ingest = auto_ingest
                self._ingestion_service = get_ingestion_service()

            async def register(self, domain_id, config, ingest=None):
                await super().register(domain_id, config)
                should_ingest = ingest if ingest is not None else self._auto_ingest
                if should_ingest:
                    await self._ensure_knowledge_base_ingested(domain_id, config)
        ```
    """

    _auto_ingest: bool
    _ingestion_service: KnowledgeIngestionService

    # Keys the ingestion layer consumes itself, which must not reach
    # ``RAGKnowledgeBase.from_config``. Everything else in the
    # knowledge-base section is forwarded verbatim — see
    # :meth:`_build_rag_config` for why that direction is the safe one.
    _MIXIN_ONLY_KEYS: ClassVar[frozenset[str]] = frozenset(
        {
            # Gate read by _ensure_knowledge_base_ingested.
            "enabled",
            # MUST stay excluded. RAGKnowledgeBase._ainit ingests
            # documents_path during construction, which would run the
            # ingest before ensure_ingested's skip-if-populated check
            # and without consulting ``force`` — every registration
            # would re-ingest the whole corpus. The ingestion service
            # reads it from kb_config directly, which is the path that
            # honours both.
            "documents_path",
            # Travels with documents_path; meaningless without it.
            "document_pattern",
        }
    )

    # Every key that says something about the embedder. The historical
    # Ollama defaults fill the gap only when the section names none of
    # them — see :meth:`_build_rag_config`.
    _EMBEDDER_KEYS: ClassVar[frozenset[str]] = frozenset(
        {"embedding", "embedding_provider", "embedding_model"}
    )

    async def _ensure_knowledge_base_ingested(
        self,
        domain_id: str,
        config: dict[str, Any],
        force: bool = False,
    ) -> EnsureIngestionResult:
        """Ensure knowledge base is ingested for a domain.

        Creates a temporary RAGKnowledgeBase from config, runs ingestion,
        and closes it. The bot's own knowledge base will be created
        separately when the bot is instantiated.

        Args:
            domain_id: Domain identifier
            config: Domain configuration (full config with bot.knowledge_base)
            force: Force re-ingestion even if already populated

        Returns:
            EnsureIngestionResult with operation details
        """
        from dataknobs_bots.knowledge.rag import RAGKnowledgeBase
        from dataknobs_bots.knowledge.service import EnsureIngestionResult

        # Extract knowledge_base config
        bot_config = config.get("bot", {})
        kb_config = bot_config.get("knowledge_base", {})

        if not kb_config.get("enabled", False):
            logger.debug("Knowledge base not enabled for %s", domain_id)
            return EnsureIngestionResult(skipped=True, reason="knowledge_base_disabled")

        logger.info("Ensuring knowledge base ingested for %s", domain_id)

        try:
            # Create RAGKnowledgeBase from config. The registration's
            # own ``domain_id`` becomes the knowledge base's binding
            # unless the config names one, so an adopter gets
            # namespaced chunk ids over a shared store with no config
            # change at all — this mixin is a manager and already holds
            # the value.
            rag_config = self._build_rag_config(kb_config, domain_id=domain_id)
            knowledge_base = await RAGKnowledgeBase.from_config(rag_config)

            try:
                result = await self._ingestion_service.ensure_ingested(
                    knowledge_base, kb_config, force=force
                )

                if result.skipped:
                    logger.debug(
                        "Knowledge base ingestion skipped for %s: %s",
                        domain_id,
                        result.reason,
                    )
                else:
                    logger.info(
                        "Knowledge base ingested for %s: %d files, %d chunks",
                        domain_id,
                        result.total_files,
                        result.total_chunks,
                    )

                return result

            finally:
                # Always close the temporary knowledge base
                if hasattr(knowledge_base, "close"):
                    await knowledge_base.close()

        except Exception as e:
            logger.error("Failed to ingest knowledge base for %s: %s", domain_id, e)
            return EnsureIngestionResult(error=str(e))

    def _build_rag_config(
        self,
        kb_config: dict[str, Any],
        *,
        domain_id: str | None = None,
    ) -> dict[str, Any]:
        """Project the knowledge-base config onto the ingest knowledge base.

        Forwards everything except :attr:`_MIXIN_ONLY_KEYS`. The
        direction matters: a bot's own knowledge base is built from the
        *whole* section (``create_knowledge_base_from_config``), so a
        projection that enumerated what to keep guaranteed the two
        would disagree about anything it had not thought of — and it
        did, silently. ``tenant_id`` was one, which meant the ingest
        wrote untagged chunks that the bot's tenant-scoped reads could
        never match: a total retrieval blackout reported as a
        successful ingest. Excluding a named few, and saying why each
        is excluded, fails in the harmless direction instead — a field
        added to ``RAGKnowledgeBaseConfig`` later arrives here on its
        own.

        A key ``RAGKnowledgeBaseConfig`` does not read is forwarded too, and
        refused there, as it is when the bot builds its own knowledge base.

        Args:
            kb_config: The knowledge_base section of bot config
            domain_id: The registration's domain, used as the knowledge
                base's binding when the config does not set one. The
                resulting precedence is ``kb_config["domain_id"]`` →
                this argument → the vector store's own ``domain_id``.

        Returns:
            Configuration dict for RAGKnowledgeBase.from_config()
        """
        rag_config: dict[str, Any] = {
            key: value for key, value in kb_config.items() if key not in self._MIXIN_ONLY_KEYS
        }

        configured_domain = rag_config.get("domain_id")
        if domain_id is not None and configured_domain is None:
            rag_config["domain_id"] = domain_id
        elif (
            domain_id is not None
            and configured_domain is not None
            and configured_domain != domain_id
        ):
            # The config wins — that is the documented precedence, and it
            # is right for a section written for one bot. But the same
            # section is routinely reused as a template across every
            # registration, and then this quietly points every domain at
            # one namespace: chunk ids stop separating, each bot's ingest
            # overwrites the last on a shared store, and nothing fails.
            # Too legitimate to refuse, too costly to leave silent.
            logger.warning(
                "Knowledge-base config sets domain_id=%r, which overrides the "
                "registration's domain %r. Every registration sharing this config "
                "will write under %r, so their chunks no longer separate. Remove "
                "domain_id from a knowledge-base section used as a template.",
                configured_domain,
                domain_id,
                configured_domain,
            )

        # The historical embedder defaults, applied only when the embedder
        # is unconfigured — which means *none* of the three keys, not two
        # of them. Applying them unconditionally is what made a configured
        # nested ``embedding`` section fall back to Ollama; testing two
        # keys while writing three did the same to a configured
        # ``embedding_model``, which is legal on its own because the
        # default provider is Ollama anyway. Either way ingest and query
        # land in different vector spaces.
        #
        # They fill as a pair. Filling one key and leaving the other to
        # the config default is the same divergence in miniature: the
        # bot's own knowledge base is built from this section with no
        # defaults of its own, so whatever the read side resolves an
        # absent key to, the ingest side has to resolve it to as well.
        if not any(key in kb_config for key in self._EMBEDDER_KEYS):
            rag_config["embedding_provider"] = "ollama"
            rag_config["embedding_model"] = "nomic-embed-text"

        return rag_config
