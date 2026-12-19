# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Which server a provider sends its requests to.

:class:`ServerInfo` is what
:meth:`~dataknobs_llm.llm.base.LLMProvider.get_server_info` answers. It is made
to be recorded, so it leaves out a URL's user name, password, query and fragment.
:func:`split_endpoint` reads the host out of a URL for it, and for the hops of
:meth:`~dataknobs_llm.llm.base.LLMProvider.get_route`.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

from dataknobs_common.structured_config import StructuredConfig

__all__ = ["LOCAL_HOP", "ServerInfo", "split_endpoint"]

#: The hop of a provider that answers in process: the text reaches no server.
LOCAL_HOP = "local"


def split_endpoint(url: str) -> tuple[str, str] | None:
    """The address in *url* without its secrets, and its host.

    A user name, password, query and fragment are dropped, since any of them
    can carry a key; the path is kept. The host is lower-cased and loses a
    trailing dot, and an IPv6 address loses its brackets. A URL with no scheme (``"ollama.com:443"``) is read as an address.

    Returns:
        ``(endpoint, host)``, or ``None`` when *url* names no host that can be
        read.
    """
    try:
        parts = urlsplit(url if "://" in url else f"//{url}")
        host, port = (parts.hostname or "").removesuffix("."), parts.port
    except ValueError:
        return None
    if not host:
        return None
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    endpoint = urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    return endpoint.removeprefix("//"), host


@dataclass(frozen=True)
class ServerInfo(StructuredConfig):
    """The server a provider's requests go to.

    A field is ``None`` when the provider does not know it.
    ``StructuredConfig`` gives ``from_dict`` / ``to_dict``.

    Attributes:
        kind: The API the provider speaks (``"ollama"``, ``"openai"``). An
            OpenAI-compatible server is ``"openai"``; ``endpoint`` tells them
            apart.
        endpoint: The URL requests go to, with any user name, password, query
            and fragment removed. Its path is kept. ``None`` for a provider that answers in
            process, and for a URL that cannot be read.
        host: The endpoint's host, which is always derived from ``endpoint``
            when there is one.
        version: The server's release, where it reports one (Ollama).
        region: The cloud region, where there is one (Bedrock).
    """

    kind: str
    endpoint: str | None = None
    host: str | None = None
    version: str | None = None
    region: str | None = None

    def __post_init__(self) -> None:
        if self.endpoint is None:
            return
        endpoint, host = split_endpoint(self.endpoint) or (None, None)
        object.__setattr__(self, "endpoint", endpoint)
        object.__setattr__(self, "host", host)
