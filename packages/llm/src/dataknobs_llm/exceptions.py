# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Custom exceptions for the LLM package.

This module defines exception types for the LLM package,
built on the common exception framework from dataknobs_common.
"""

from typing import Any

from dataknobs_common import (
    DataknobsError,
    OperationError,
    ResourceError,
)
from dataknobs_common.exceptions import RateLimitError, ValidationError

# Create LLMError as alias to DataknobsError for backward compatibility
LLMError = DataknobsError

__all__ = [
    "ContextLengthExceededError",
    "DestinationNotAllowedError",
    "LLMError",
    "RateLimitError",
    "ResponseQueueExhaustedError",
    "SchemaVersionError",
    "StorageError",
    "ToolsNotSupportedError",
    "VersioningError",
]


class ContextLengthExceededError(ValidationError):
    """The request exceeded the model's input context window.

    A specialization of :class:`~dataknobs_common.exceptions.ValidationError`
    (context overflow is a 400 / invalid request), so existing
    ``except ValidationError`` handlers keep matching. Catch this narrower type
    to react to context overflow specifically — compact history and retry,
    switch to a larger-context model, or surface a distinct message. The
    original vendor SDK error is preserved on ``__cause__``.

    Attributes:
        prompt_tokens: How long the prompt was, where the vendor said; else
            ``None``.
        context_window: The window the request was refused against, where the
            vendor said; else ``None``. This is the window the server used,
            which need not be the one a request asked for: a requested window
            (Ollama's ``num_ctx``) is a request, not a promise.

    Both are kept off ``context``, which is rendered at HTTP boundaries.
    """

    def __init__(
        self,
        message: str,
        context: dict[str, Any] | None = None,
        details: dict[str, Any] | None = None,
        *,
        prompt_tokens: int | None = None,
        context_window: int | None = None,
    ) -> None:
        super().__init__(message, context=context, details=details)
        self.prompt_tokens = prompt_tokens
        self.context_window = context_window


class DestinationNotAllowedError(OperationError):
    """A request would leave the hosts ``LLMConfig.allowed_destinations`` names.

    Raised before anything is sent, with one exception, which :attr:`sent`
    marks: a server whose reply says it passed the request on to a host outside
    the list.

    Not a ``ValidationError``: what is refused is where this deployment sends
    text, not what its caller asked. The message names hosts, so it is for an
    operator.

    Attributes:
        model: The model the request was for.
        destination: The host that is not allowed; ``None`` when where the
            request goes is not known, which is refused too.
        sent: Whether the text had already left.
    """

    def __init__(
        self, message: str, *, model: str, destination: str | None = None, sent: bool = False
    ) -> None:
        super().__init__(message)
        self.model = model
        self.destination = destination
        self.sent = sent


class VersioningError(OperationError):
    """Base exception for versioning-related errors."""

    pass


class StorageError(ResourceError):
    """Exception raised for storage operation errors."""

    pass


class SchemaVersionError(OperationError):
    """Exception raised for schema version incompatibilities."""

    pass


class ResponseQueueExhaustedError(OperationError):
    """EchoProvider response queue exhausted in strict mode.

    Raised when ``strict=True`` and a ``complete()`` call is made after
    all scripted responses have been consumed.  Indicates the test
    scripted fewer responses than the code actually needed.
    """

    def __init__(self, call_count: int) -> None:
        self.call_count = call_count
        super().__init__(
            f"EchoProvider response queue exhausted after {call_count} "
            f"call(s) (strict mode). The test scripted fewer responses "
            f"than the code requires. Either add more responses to the "
            f"queue or set strict=False to fall back to echo behavior."
        )


class ToolsNotSupportedError(OperationError):
    """Model does not support tool/function calling."""

    def __init__(self, model: str, suggestion: str = "") -> None:
        self.model = model
        self.suggestion = suggestion
        msg = f"Model '{model}' does not support tools."
        if suggestion:
            msg = f"{msg} {suggestion}"
        super().__init__(msg)
