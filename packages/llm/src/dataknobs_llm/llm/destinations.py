# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Which hosts a provider may send a caller's text to.

:attr:`~dataknobs_llm.llm.base.LLMConfig.allowed_destinations` is a list of
entries in the forms :func:`check_allowed_destinations` accepts, and every hop of
a request's route (:meth:`~dataknobs_llm.llm.base.LLMProvider.get_route`) must be
covered by one of them (:func:`destination_allowed`).

A host is compared as written. No name is resolved, so a DNS answer cannot move
the boundary.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable, Sequence
from typing import Any

from dataknobs_common.exceptions import ValidationError

__all__ = ["LOCAL_DESTINATION", "check_allowed_destinations", "destination_allowed"]

#: The entry for this machine: an answer made in process, or a loopback host.
LOCAL_DESTINATION = "local"

_LABEL = re.compile(r"[a-z0-9_]([a-z0-9_-]*[a-z0-9_])?")

_FORMS = (
    "'local' (this machine), a host name or IP address with no scheme or port, "
    "'*.example.com' (any host under it), or an IP range such as '10.0.0.0/8'"
)


def check_allowed_destinations(entries: Any) -> None:
    """Refuse a list of entries that would not mean what it says.

    Entries may be:

    - ``"local"``: an answer made in process, ``localhost``, ``127.0.0.0/8`` and
      ``::1``;
    - a host name or an IP address, matched exactly;
    - ``"*.example.com"``: any host under ``example.com``, but not
      ``example.com`` itself. A ``*`` further in stands for one label, as in
      ``"bedrock-runtime.*.amazonaws.com"``;
    - an IP range, ``"10.0.0.0/8"``, which covers only a host written as an
      address.

    Raises:
        ValidationError: *entries* is not a list, is empty (it would refuse
            every request), or holds an entry in none of those forms.
    """
    if isinstance(entries, str) or not isinstance(entries, Sequence):
        raise ValidationError(
            f"allowed_destinations must be a list of entries; got {type(entries).__name__}"
        )
    if not entries:
        raise ValidationError(
            "allowed_destinations is empty, which would refuse every request. Name what "
            "is allowed, or leave it unset for no limit."
        )
    for entry in entries:
        if not isinstance(entry, str) or not _readable(_normal(entry)):
            raise ValidationError(
                f"allowed_destinations entry {entry!r} is not one of the forms it takes: {_FORMS}."
            )


def destination_allowed(hop: str, entries: Iterable[str]) -> bool:
    """Whether one of *entries* covers the host *hop*.

    A *hop* with a ``*`` in it stands for some host matching it, which one is not
    known, so only an entry covering all of them allows it.

    ``"local"`` covers a loopback host here. An answer made in process has no
    host, and is the caller's to recognise: a *hop* spelled ``local`` is a
    machine of that name.
    """
    return any(_covers(_normal(entry), hop) for entry in entries)


def _normal(entry: str) -> str:
    return entry.strip().lower().removesuffix(".")


def _readable(entry: str) -> bool:
    if entry == LOCAL_DESTINATION or _address(entry) is not None:
        return True
    if "/" in entry:
        return _network(entry) is not None
    labels = entry.split(".")
    if not all(label == "*" or _LABEL.fullmatch(label) for label in labels):
        return False
    # A last label of digits is a mistyped address, and "*" there covers the world.
    return labels[-1] != "*" and not labels[-1].isdigit()


def _covers(entry: str, hop: str) -> bool:
    address = _address(hop)
    if entry == LOCAL_DESTINATION:
        return hop == "localhost" or (address is not None and address.is_loopback)
    if address is not None:
        network = _network(entry)
        return network is not None and address in network
    given, wanted = entry.split("."), hop.split(".")
    if given[0] == "*":
        given = given[1:]
        if len(wanted) <= len(given):
            return False
        wanted = wanted[-len(given) :]
    return len(given) == len(wanted) and all(
        g in ("*", w) for g, w in zip(given, wanted, strict=True)
    )


def _address(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """*host* as an address, an IPv4 one written as IPv6 read as IPv4."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return None
    mapped = address.ipv4_mapped if isinstance(address, ipaddress.IPv6Address) else None
    return mapped or address


def _network(entry: str) -> ipaddress.IPv4Network | ipaddress.IPv6Network | None:
    """*entry* as an IP range; one address is a range of itself."""
    address = _address(entry)
    try:
        return ipaddress.ip_network(entry if address is None else str(address))
    except ValueError:
        return None
