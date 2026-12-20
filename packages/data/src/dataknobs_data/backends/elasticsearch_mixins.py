# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Shared mixins for Elasticsearch backend implementations."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np

from ..fields import Field, FieldType, VectorField
from ..records import Record
from .elasticsearch_query import LIST_FIELDS, list_paths

if TYPE_CHECKING:
    from ..query import Query
    from .elasticsearch_query import FieldTypes

logger = logging.getLogger(__name__)


def replacing_script(doc: dict[str, Any]) -> dict[str, Any]:
    """The script of an update that replaces the stored document with ``doc``.

    A partial update (``doc``) merges into the stored document instead, keeping
    every field, nested key and metadata key the new one lacks. Indexing would
    replace it, and would also create a document that is not there.

    ``doc`` is a parameter, so one compiled script serves every update.
    """
    return {"lang": "painless", "source": "ctx._source = params.doc", "params": {"doc": doc}}


def es_version_token(seq_no: int, primary_term: int) -> str:
    """Compose the opaque optimistic-concurrency token for an ES document.

    Elasticsearch's native optimistic concurrency uses the pair
    (``_seq_no``, ``_primary_term``); a single opaque ``"{seq_no}:{primary_term}"``
    string carries both so ``get_version`` fits the one-token contract. Shared
    by the sync and async Elasticsearch backends so the two cannot drift.
    """
    return f"{seq_no}:{primary_term}"


def parse_es_version_token(token: str) -> tuple[int, int]:
    """Split an ES version token back into ``(seq_no, primary_term)``.

    Inverse of :func:`es_version_token`. Raises ``ValueError`` on a malformed
    token (the caller passed something that did not come from ``get_version``).
    """
    seq_no_str, _, primary_term_str = token.partition(":")
    if not primary_term_str:
        raise ValueError(f"Malformed Elasticsearch version token: {token!r}")
    return int(seq_no_str), int(primary_term_str)


class ElasticsearchBaseConfig:
    """Mixin for parsing Elasticsearch configuration."""

    def _parse_elasticsearch_config(self, config: dict[str, Any]) -> tuple[str, int, str, dict]:
        """Parse Elasticsearch configuration.

        Args:
            config: Configuration dictionary

        Returns:
            Tuple of (host, port, index_name, extra_config)
        """
        host = config.get("host", "localhost")
        port = config.get("port", 9200)
        index = config.get("index", "records")

        # Extract other config options
        extra_config = {
            "refresh": config.get("refresh", True),
            "settings": config.get(
                "settings",
                {
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                },
            ),
            "mappings": config.get("mappings"),
        }

        return host, port, index, extra_config


#: The longest string a field's keyword sub-field indexes. Lucene refuses a
#: term past 32766 bytes, and the document with it; this many characters fit
#: whatever they are. A longer one is stored and text-searched, not compared.
KEYWORD_IGNORE_ABOVE = 8191


def _merge_mapping(base: Any, override: Any) -> Any:
    """``base`` with ``override`` laid over it, key by key.

    A field definition naming another ``type`` replaces the base's, whose other
    parameters belong to the type it names.
    """
    if not (isinstance(base, dict) and isinstance(override, dict)):
        return override
    if "type" in override and override["type"] != base.get("type", override["type"]):
        return override
    return {
        **base,
        **{k: _merge_mapping(base[k], v) if k in base else v for k, v in override.items()},
    }


class ElasticsearchIndexManager:
    """Mixin for Elasticsearch index management."""

    @classmethod
    def index_definition(
        cls,
        mappings: dict[str, Any] | None,
        settings: dict[str, Any] | None,
        vector_fields: dict[str, int] | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """The mappings and settings a new index is created with.

        Args:
            mappings: Configured mappings, laid over the declared ones. Configured
                ``dynamic_templates`` are tried first.
            settings: Configured settings, in place of the default ones.
            vector_fields: Vector field names to dimensions.

        Returns:
            The mappings and the settings.
        """
        declared = cls.get_index_mappings(vector_fields)
        if mappings:
            templates = [
                *mappings.get("dynamic_templates", []),
                *declared["dynamic_templates"],
            ]
            declared = {**_merge_mapping(declared, mappings), "dynamic_templates": templates}
        return declared, settings or cls.get_knn_index_settings()

    @staticmethod
    def get_index_mappings(vector_fields: dict[str, int] | None = None) -> dict:
        """Get index mappings with vector field support.

        A string in a record's data or metadata is text, for searching its words, with a
        ``keyword`` sub-field holding its full value for comparing and sorting.
        ``date_detection`` is off, so a string stays one whatever the first
        document holds: two strings compare as text, as on every backend. A field
        wanted as a time is mapped as ``date`` in the configured mappings.

        Args:
            vector_fields: Dict mapping vector field names to dimensions

        Returns:
            Elasticsearch mappings dictionary
        """
        mappings: dict[str, Any] = {
            "date_detection": False,
            "dynamic_templates": [
                {
                    f"{half}_strings": {
                        "path_match": f"{half}.*",
                        "match_mapping_type": "string",
                        "mapping": {
                            "type": "text",
                            "fields": {
                                "keyword": {
                                    "type": "keyword",
                                    "ignore_above": KEYWORD_IGNORE_ABOVE,
                                }
                            },
                        },
                    }
                }
                for half in ("data", "metadata")
            ],
            "properties": {
                "id": {"type": "keyword"},
                "data": {"type": "object", "properties": {}},
                "metadata": {"type": "object", "enabled": True},
                # Matched through the sub-field; see ``elasticsearch_query``.
                LIST_FIELDS: {
                    "type": "keyword",
                    "index": False,
                    "doc_values": False,
                    "fields": {"keyword": {"type": "keyword"}},
                },
                "created_at": {"type": "date"},
                "updated_at": {"type": "date"},
            },
        }

        # Add vector field mappings if specified
        if vector_fields:
            for field_name, dimensions in vector_fields.items():
                # Use dense_vector type for vector fields nested under data
                data_props = mappings["properties"]["data"]["properties"]
                data_props[field_name] = {
                    "type": "dense_vector",
                    "dims": dimensions,
                    "index": True,
                    "similarity": "cosine",  # Default similarity
                }

        return mappings

    @staticmethod
    def get_knn_index_settings() -> dict:
        """Get index settings optimized for KNN search.

        Returns:
            Index settings dictionary
        """
        return {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            # Note: "knn" setting is not needed for standard Elasticsearch
            # KNN is enabled by having dense_vector fields with index=true
        }


class ElasticsearchVectorSupport:
    """Mixin for vector field detection and tracking."""

    def __init__(self) -> None:
        """Initialize vector support tracking."""
        self.vector_fields: dict[str, int] = {}  # field_name -> dimensions
        self.vector_enabled = False

    def _detect_vector_fields(self, record: Record) -> dict[str, int]:
        """Detect vector fields in a record.

        Args:
            record: Record to examine

        Returns:
            Dict mapping field names to dimensions
        """
        vector_fields = {}

        for field_name, field_obj in record.fields.items():
            if field_obj.type in (FieldType.VECTOR, FieldType.SPARSE_VECTOR):
                if isinstance(field_obj, VectorField) and field_obj.value is not None:
                    # Get dimensions from the vector value
                    if isinstance(field_obj.value, (list, np.ndarray)):
                        dims = (
                            len(field_obj.value)
                            if isinstance(field_obj.value, list)
                            else field_obj.value.shape[0]
                        )
                        vector_fields[field_name] = dims
                        logger.debug(f"Detected vector field '{field_name}' with {dims} dimensions")

        return vector_fields

    def _has_vector_fields(self, record: Record) -> bool:
        """Check if a record has vector fields.

        Args:
            record: Record to check

        Returns:
            True if record has vector fields
        """
        return len(self._detect_vector_fields(record)) > 0

    def _update_vector_tracking(self, record: Record) -> None:
        """Update tracking of vector fields from a record.

        Args:
            record: Record to examine
        """
        detected = self._detect_vector_fields(record)
        for field_name, dims in detected.items():
            if field_name not in self.vector_fields:
                self.vector_fields[field_name] = dims
                logger.info(f"Tracking new vector field '{field_name}' with {dims} dimensions")


class ElasticsearchErrorHandler:
    """Mixin for consistent error handling."""

    @staticmethod
    def _handle_elasticsearch_error(error: Exception, operation: str) -> NoReturn:
        """Raise the error an operation failed with.

        Args:
            error: The exception that occurred
            operation: Description of the operation that failed

        Raises:
            ValueError: For a rejected request, or something that is missing.
            RuntimeError: When the server did not answer.
            Exception: ``error`` itself, for anything else.
        """
        from elasticsearch import (
            ConnectionError,
            NotFoundError,
            RequestError,
            TransportError,
        )

        if isinstance(error, ConnectionError):
            logger.error(f"Connection error during {operation}: {error}")
            raise RuntimeError(f"Failed to connect to Elasticsearch: {error}") from error
        elif isinstance(error, NotFoundError):
            logger.warning(f"Resource not found during {operation}: {error}")
            raise ValueError(f"Resource not found: {error}") from error
        elif isinstance(error, RequestError):
            logger.error(f"Bad request during {operation}: {error}")
            raise ValueError(f"Invalid request: {error}") from error
        elif isinstance(error, TransportError):
            logger.error(f"Transport error during {operation}: {error}")
            raise RuntimeError(f"Elasticsearch transport error: {error}") from error
        else:
            logger.error(f"Unexpected error during {operation}: {error}")
            raise error


def vector_tracking_metadata(field: Any, dimensions: int) -> dict[str, Any]:
    """What a vector field needs stored beside its value to come back whole.

    Elasticsearch keeps only the vector's numbers in ``data``; everything else
    about the field is carried in the record's ``metadata`` under
    ``vector_fields``. Both backends built this dict inline and identically,
    and both omitted ``metadata`` --- so the content digest and the assembly
    description that decide staleness were written by the synchronizer and
    silently dropped on the way to the index. A field that comes back without
    a digest is treated as current, so on Elasticsearch a corpus could never
    be re-embedded after the first sweep.

    Args:
        field: The vector field being stored.
        dimensions: Declared dimensions for this field on the index.

    Returns:
        The tracking entry for ``record.metadata["vector_fields"][name]``.
    """
    return {
        "type": "vector",
        "dimensions": dimensions,
        "source_field": field.source_field,
        "model": getattr(field, "model_name", None),
        "model_version": getattr(field, "model_version", None),
        "metadata": dict(getattr(field, "metadata", None) or {}),
    }


class ElasticsearchRecordSerializer:
    """Mixin for record serialization with vector field handling."""

    @staticmethod
    def _record_to_document(record: Record) -> dict[str, Any]:
        """Convert a record to an Elasticsearch document.

        Args:
            record: Record to convert

        Returns:
            Document dictionary for Elasticsearch
        """
        # Serialize the record data
        data_dict = {}

        for field_name, field_obj in record.fields.items():
            if isinstance(field_obj, VectorField) and field_obj.value is not None:
                # Convert numpy arrays to lists for JSON serialization
                if isinstance(field_obj.value, np.ndarray):
                    data_dict[field_name] = field_obj.value.tolist()
                else:
                    data_dict[field_name] = field_obj.value
            else:
                data_dict[field_name] = field_obj.value

        # Create the document
        doc: dict[str, Any] = {
            "data": data_dict,
            "metadata": record.metadata,
        }
        lists = list_paths(data=data_dict, metadata=record.metadata or {})
        if lists:
            doc[LIST_FIELDS] = lists

        # Add timestamps if they exist as attributes
        if hasattr(record, "created_at") and record.created_at:
            doc["created_at"] = record.created_at.isoformat()
        if hasattr(record, "updated_at") and record.updated_at:
            doc["updated_at"] = record.updated_at.isoformat()

        # Add ID if present
        if record.id:
            doc["id"] = record.id

        return doc

    @staticmethod
    def _document_to_record(doc: dict[str, Any], doc_id: str | None = None) -> Record:
        """Convert an Elasticsearch document to a record.

        Args:
            doc: Document from Elasticsearch
            doc_id: Document ID from Elasticsearch

        Returns:
            Record instance
        """
        # Get the source data
        source = doc.get("_source", doc)

        # Extract data and metadata
        data = source.get("data", {})
        metadata = source.get("metadata", {})

        # Create fields
        fields: dict[str, Field] = {}
        for field_name, value in data.items():
            # Check if this is a vector field based on metadata
            field_meta = metadata.get("vector_fields", {}).get(field_name, {})

            if field_meta.get("type") == "vector" or (
                isinstance(value, list)
                and len(value) > 0
                and all(isinstance(v, (int, float)) for v in value)
            ):
                # This looks like a vector field
                vector_value = (
                    np.array(value, dtype=np.float32) if value else np.array([], dtype=np.float32)
                )
                fields[field_name] = VectorField(
                    name=field_name,
                    value=vector_value,
                    source_field=field_meta.get("source_field"),
                    model_name=field_meta.get("model"),
                    model_version=field_meta.get("model_version"),
                    # Restoring this is what lets a staleness digest survive
                    # the round trip. `VectorField.__init__` re-derives
                    # dimensions, source_field and model over the top, so
                    # handing back the whole stored dict is safe.
                    metadata=field_meta.get("metadata"),
                )
            else:
                # Regular field - infer type from value
                field_type = FieldType.STRING  # default
                if isinstance(value, bool):
                    field_type = FieldType.BOOLEAN
                elif isinstance(value, int):
                    field_type = FieldType.INTEGER
                elif isinstance(value, float):
                    field_type = FieldType.FLOAT
                elif isinstance(value, dict) or (
                    isinstance(value, (list, tuple))
                    and not all(isinstance(v, (int, float)) for v in value)
                ):
                    field_type = FieldType.JSON

                fields[field_name] = Field(
                    name=field_name,
                    value=value,
                    type=field_type,
                )

        # Create the record - pass fields as OrderedDict since they're Field objects
        from collections import OrderedDict

        record = Record(data=OrderedDict(fields), metadata=metadata)

        # Set ID from document
        if doc_id:
            record.id = doc_id
        elif "_id" in doc:
            record.id = doc["_id"]
        elif "id" in source:
            record.id = source["id"]

        # Set timestamps if available (as attributes, not fields)
        if source.get("created_at"):
            from datetime import datetime

            record.created_at = datetime.fromisoformat(source["created_at"])

        if source.get("updated_at"):
            from datetime import datetime

            record.updated_at = datetime.fromisoformat(source["updated_at"])

        return record


class ElasticsearchQueryBuilder:
    """Mixin for building Elasticsearch queries."""

    @staticmethod
    def _build_filter_query(filter_query: Query | None, types: FieldTypes) -> dict[str, Any] | None:
        """Build an Elasticsearch pre-filter clause from a Query.

        Vector and hybrid search pre-filter through the same shared translator
        as the plain search paths, so the pre-filter honors the full operator
        set and resolves ``id`` to the record's storage key. Equality is exact
        (``term`` on the field's full value), not analyzed. Returns ``None``
        when there is nothing to filter.
        """
        from .elasticsearch_query import build_bool_query

        if not filter_query or not filter_query.filters:
            return None
        return build_bool_query(filter_query.filters, types)
