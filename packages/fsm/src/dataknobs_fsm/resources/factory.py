# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Build a resource provider from its configured ``type``.

One function, :func:`build_provider`, called by both ways of declaring a
resource: an entry under a configuration file's ``resources:`` (through
``FSMBuilder``) and a typed dict handed to
:meth:`~dataknobs_fsm.resources.manager.ResourceManager.register_from_dict`
(through ``register_resource`` and ``SimpleFSM(resources=...)``). The dict form
is that same entry without its ``name`` and goes through the same model, so a
resource declared either way is checked and built alike.

It lives here, beside the manager, rather than in the builder because the
manager needs it and the builder already imports the manager. The model it
takes, :class:`~dataknobs_fsm.config.schema.ResourceConfig`, imports nothing
from this package, so reading it from here closes no cycle.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from dataknobs_common.imports import resolve_class
from dataknobs_fsm.config.schema import ResourceConfig
from dataknobs_fsm.resources.base import IResourceProvider


# `llm` and `vector_store` are deliberately absent. `ResourceType` still offers
# both, but neither has a module here to point at: `llm` moved to
# `dataknobs-llm`, and `vector_store` was never written --- the entry named a
# module that has no commit adding it. Both raised `ModuleNotFoundError` naming
# an internal path. They are refused here, with what to use instead, rather
# than by the schema: the schema is what a configuration file is checked
# against, and dropping them there would only move the refusal to a less
# specific message at the same moment --- registration.
class ResourceBuildError(ValueError):
    """A resource entry names no provider this package can build.

    Raised by :func:`build_provider` itself, before any provider code runs,
    and always naming the resource. A ``ValueError``, as the refusal always
    was.
    """


_NO_PROVIDER_HERE = {
    "llm": (
        "LLM resources are provided by dataknobs-llm: declare type 'custom' with "
        "class 'dataknobs_llm.fsm_integration.resources:LLMResource'"
    ),
    "vector_store": (
        "no vector-store provider was ever implemented; declare type 'custom' "
        "with a provider class of your own"
    ),
}
_BUILTIN_PROVIDERS = {
    "database": "dataknobs_fsm.resources.database:DatabaseResourceAdapter",
    "async_database": "dataknobs_fsm.resources.database:AsyncDatabaseResourceAdapter",
    "filesystem": "dataknobs_fsm.resources.filesystem:FileSystemResource",
    "http": "dataknobs_fsm.resources.http:HTTPServiceResource",
}


def build_provider(config: ResourceConfig) -> IResourceProvider:
    """Build the provider a resource entry's ``type`` names.

    Args:
        config: One resource entry, as a configuration file declares it.

    Returns:
        The provider, constructed from ``config.config``, and given the
        entry's ``name`` if its constructor takes one.

    Raises:
        ResourceBuildError: A ``ValueError`` naming the resource, if its type
            has no provider here, or a ``custom`` entry names no ``class``.
        DottedPathError: If a ``custom`` resource's ``class`` cannot be
            resolved.
        DottedPathTypeError: If it resolves to something that is not an
            :class:`IResourceProvider`.
    """
    # `.value`: `ResourceType` is a `str` enum, so formatting the member itself
    # renders `ResourceType.LLM` --- a name no configuration ever spells.
    resource_type = config.type.value
    if resource_type == "custom":
        if "class" not in config.config:
            raise ResourceBuildError(
                f"Resource {config.name!r} is of type 'custom' and needs a 'class' in "
                "its config, naming the provider class"
            )
        class_path = config.config["class"]
    else:
        class_path = _BUILTIN_PROVIDERS.get(resource_type)
        if not class_path:
            reason = _NO_PROVIDER_HERE.get(resource_type, "no provider is registered for it")
            raise ResourceBuildError(
                f"Resource {config.name!r} has type {resource_type!r}, which "
                f"dataknobs_fsm cannot build: {reason}"
            )

    # Resolved through the canonical resolver, which returns the class and
    # leaves construction here --- so a mistyped `class:` is rejected before its
    # `__init__` runs, rather than built and only failing at acquisition.
    resource_class = resolve_class(class_path, IResourceProvider)

    # `class` names the provider; it is not one of its arguments, and it cannot
    # be: `class` is a reserved word, so no `__init__` can declare it. The
    # sibling site in `dataknobs_config` drops it the same way.
    kwargs = {key: value for key, value in config.config.items() if key != "class"}
    # `inspect.signature` rather than `__init__.__code__.co_varnames`, which
    # does not exist on a slot-wrapper `__init__` --- a provider declaring no
    # constructor of its own inherits `object.__init__`.
    try:
        accepts_name = "name" in inspect.signature(resource_class).parameters
    except (TypeError, ValueError):
        # Signature unavailable (a builtin or C extension). Assume not.
        accepts_name = False
    if accepts_name:
        kwargs["name"] = config.name
    return resource_class(**kwargs)


def _check_name(name: str, entry: Mapping[str, Any]) -> None:
    """Refuse a dict whose own ``name`` disagrees with its registration."""
    if entry.get("name", name) != name:
        raise ValueError(
            f"Resource {name!r} is registered under that name, but its configuration "
            f"names it {entry['name']!r}"
        )


def resource_entry(name: str, entry: Mapping[str, Any]) -> ResourceConfig:
    """Read a typed resource dict as the configuration entry it stands for.

    The dict is a ``resources:`` entry whose ``name`` comes from the
    registration instead: ``{"type": "database", "config": {...}}``. A ``name``
    in the dict is accepted only when it agrees, as it is for static data.

    Args:
        name: The name the resource is registered under.
        entry: The resource's ``type`` and the entry's other fields.

    Returns:
        The validated entry.

    Raises:
        ValueError: Naming the resource, if the entry names another resource,
            or the schema refuses it --- an unknown or upper-case ``type``, or a
            provider parameter written beside ``type`` rather than under
            ``config``.
    """
    _check_name(name, entry)
    try:
        return ResourceConfig.model_validate({**entry, "name": name})
    except ValidationError as error:
        misplaced = any(detail["type"] == "extra_forbidden" for detail in error.errors())
        hint = " (provider parameters go under 'config')" if misplaced else ""
        raise ValueError(
            f"Resource {name!r} is not a valid resource entry{hint}: {error}"
        ) from error


def static_data(name: str, entry: Mapping[str, Any]) -> Any:
    """The value an untyped resource dict hands out: its ``data``.

    Args:
        name: The name the resource is registered under.
        entry: ``{"data": ...}``, optionally with a ``name`` that agrees.

    Returns:
        ``entry["data"]``, or an empty dict when it has none.

    Raises:
        ValueError: Naming the resource, if the dict names another resource or
            carries any other key --- with no ``type``, nothing would read it.
    """
    _check_name(name, entry)
    unread = sorted(set(entry) - {"data", "name"})
    if unread:
        raise ValueError(
            f"Resource {name!r} has no 'type', so it is static data and takes only "
            f"'data'; it also gave {unread}. Name a 'type' to build a provider."
        )
    return entry.get("data", {})
