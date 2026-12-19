# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Typed-configuration base class and consumer-side dispatch mixin.

``StructuredConfig`` is the typed successor to
``dataknobs_config.builders.ConfigurableBase``. It enforces
dataclass-ness, provides auto-derived ``from_dict`` / ``to_dict`` via
``dataclasses.fields()`` introspection, and offers a per-class
``_normalize_dict`` override hook for cases that need pre-projection
dict normalization (e.g., Postgres connection-string assembly).

``StructuredConfigConsumer[ConfigT]`` is the mixin for classes
constructed from a ``StructuredConfig`` subclass. It provides
typed/dict/loose-kwarg dispatch in a single ``__init__``, a typed
``self.config`` property, a one-line ``cls.from_config`` classmethod,
and a ``_setup()`` hook for subclass-specific initialization.

These primitives generalize the per-backend hand-rolled pattern
shipped for the four event-bus backends. Downstream consumers in the
data, vector, and bots packages plug into them in place of the
``ConfigurableBase`` kwarg-splat predecessor.

Relationship to ``Serializable``:
    ``StructuredConfig`` instances structurally satisfy the
    ``Serializable`` protocol (``to_dict`` / ``from_dict`` are both
    present). The two are complementary — ``Serializable`` is the
    right tool for data interchange (``Record``, ``Field``,
    provenance, audit logs); ``StructuredConfig`` is the right tool
    for configuration. No nominal inheritance — the structural
    relationship is sufficient.

Relationship to ``ConfigurableBase``:
    ``StructuredConfigConsumer`` is the typed successor. Existing
    ``ConfigurableBase`` adopters keep working until that class is
    removed in a future release.

Environment-variable substitution:
    Consumers that want ``${VAR}`` expansion before field projection
    call ``substitute_env_vars(raw_dict)`` (from ``dataknobs_config``)
    themselves and pass the result to ``cls.from_dict(...)``. The
    helper is intentionally not invoked inside ``StructuredConfig``
    to keep ``dataknobs-common`` from depending on
    ``dataknobs-config``.
"""

from __future__ import annotations

import dataclasses
import datetime
import decimal
import difflib
import fractions
import functools
import hashlib
import inspect
import json
import logging
import math
import pathlib
import threading
import types
import uuid
from collections.abc import Callable, Iterable, Mapping
from enum import Enum
from typing import (
    Any,
    ClassVar,
    Generic,
    Literal,
    Self,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

from dataknobs_common.exceptions import ConfigFieldError, ConfigurationError, _value_free
from dataknobs_common.registry import Registry, _bind_structured_config
from dataknobs_common.serialization import jsonify

logger = logging.getLogger(__name__)

# ``X | None`` (PEP 604) yields ``types.UnionType``; ``Optional[X]`` /
# ``Union[...]`` yield ``typing.Union``. Both must be recognised as unions
# when decomposing field annotations.
_UNION_ORIGINS = (Union, types.UnionType)
# Container origins whose element type(s) may themselves be (or contain) a
# ``StructuredConfig`` subclass and therefore need element-wise coercion.
_SEQUENCE_ORIGINS = (list, tuple, set, frozenset)

# Interior ``Mapping``/``list`` keys whose (truthy) values ``_redacted_repr``
# masks regardless of the parent field name. Polymorphic/discriminated config
# sections (``vector_store``, ``embedding``, ``llm``, ...) are held as raw
# mappings whose schema is owned by another package and dispatched by a
# discriminator key, so the parent has no typed field to redact — key-name is
# the only handle available at that layer (exactly as the subsystem registries
# dispatch on a key-name discriminator). These are matched case-insensitively
# and *exactly* (not as a substring), so a benign ``token_count`` is never
# masked.
#
# Why these names and not the bare generics ``token`` / ``secret``: interior
# matching targets raw dict sections whose schema is owned by *another* package
# (``vector_store``, ``embedding``, ``llm``). A false positive there masks a
# benign key the consumer cannot rename (it's a third-party schema) and cannot
# remove from this set (the default set is frozen, ``_SENSITIVE_FIELDS`` only
# adds). So the default set holds only names that are almost never benign. Bare
# ``token`` (NLP tokens, pagination/page tokens, CSRF tokens) and bare
# ``secret`` (a ``secret`` boolean flag, a ``secret_name`` *reference* to a
# vault) are deliberately excluded in favour of the unambiguous compound names
# below.
#
# A class needing a non-default interior key masked adds it to its
# ``_SENSITIVE_FIELDS``; a process that needs one masked globally across opaque
# sections calls :func:`register_sensitive_interior_key`. Both only *add* —
# there is no remove (redaction is fail-closed). Display-only: ``to_dict`` is
# never redacted.
_DEFAULT_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "password",
        "connection_string",
        "client_secret",
        "secret_key",
        "secret_access_key",
        "access_token",
        "refresh_token",
        "auth_token",
        "bearer_token",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
    }
)

# Process-global interior keys registered at runtime via
# :func:`register_sensitive_interior_key`. Add-only (never removed) so a
# consumer cannot configuration-disable credential masking. Stored lowercase to
# match the case-insensitive interior comparison; folded into the per-class
# redaction set by :func:`_interior_sensitive_keys`, whose cache is cleared on
# every registration.
_EXTRA_SENSITIVE_INTERIOR_KEYS: set[str] = set()

# Guards the read-check-update-clear of ``_EXTRA_SENSITIVE_INTERIOR_KEYS`` in
# ``register_sensitive_interior_key`` and the snapshot read in
# ``_interior_sensitive_keys``. Registration is typically a startup-time call,
# but a ``repr`` (via ``_interior_sensitive_keys``) can run on any thread; the
# lock keeps a concurrent registration from raising ``RuntimeError: Set changed
# size during iteration`` while the snapshot ``frozenset(...)`` iterates the
# live set. (The add-only invariant holds without the lock — ``update`` happens
# before ``cache_clear``, so a recompute always sees the new keys — but the
# iteration race is a real, if narrow, robustness defect in shared infra.)
_sensitive_keys_lock = threading.Lock()


def register_sensitive_interior_key(*names: str) -> None:
    """Add interior key name(s) to the process-global redaction set.

    Extends the set of keys masked inside raw ``Mapping``/``list`` config
    sections (see :func:`_redact_value`) for *every* ``StructuredConfig``
    subclass — the global counterpart to a per-class ``_SENSITIVE_FIELDS``
    entry. Intended for a consumer with custom opaque sections whose
    credential key is not one of the unambiguous defaults (e.g. a private
    ``vault_ref``).

    Add-only by design: there is no corresponding removal. Redaction is a
    fail-closed security feature — configuration must never be able to turn
    credential masking *off*. Names are stored lowercase (interior matching is
    case-insensitive) and matched exactly, not as substrings. Affects display
    only; ``to_dict`` is never redacted.

    Idempotent and cheap: registering an already-present name is a no-op, and
    the per-class :func:`_interior_sensitive_keys` cache is invalidated only
    when the set actually changes.
    """
    added = {name.lower() for name in names if name}
    with _sensitive_keys_lock:
        if added - _EXTRA_SENSITIVE_INTERIOR_KEYS:
            _EXTRA_SENSITIVE_INTERIOR_KEYS.update(added)
            _interior_sensitive_keys.cache_clear()


@functools.cache
def _interior_sensitive_keys(cls: type) -> frozenset[str]:
    """Per-class interior-key redaction set, computed once and cached.

    Unions the frozen module defaults, any runtime-registered extras
    (:func:`register_sensitive_interior_key`), and the class's own
    ``_SENSITIVE_FIELDS`` (lower-cased so interior matching is
    case-insensitive). ``_SENSITIVE_FIELDS`` is a class-definition-time
    ``ClassVar`` and the defaults are frozen, so the result is stable per class
    except across a runtime registration — which clears this cache. Mirrors the
    per-class caching of :func:`_resolved_hints`, keeping the union off the
    ``repr`` hot path.
    """
    sensitive_fields: frozenset[str] = getattr(cls, "_SENSITIVE_FIELDS", frozenset())
    # Snapshot the live mutable set under the lock so a concurrent
    # ``register_sensitive_interior_key`` cannot mutate it mid-iteration.
    with _sensitive_keys_lock:
        extras = frozenset(_EXTRA_SENSITIVE_INTERIOR_KEYS)
    return _DEFAULT_SENSITIVE_KEYS | extras | frozenset(name.lower() for name in sensitive_fields)


#: Discriminator and metadata keys the object-graph layer owns, tolerated by
#: :meth:`StructuredConfig.from_dict` under ``_UNKNOWN_KEYS = "raise"``.
#:
#: An object builder pops ``class``/``factory``/``type``/``name`` and the
#: database factories strip ``backend``, so a config reaching ``from_dict``
#: through the documented route carries none of them. A config handed to ``from_dict``
#: directly still can -- a resource adapter that forwards
#: ``{"type": backend, **config}`` verbatim, for instance -- and none of these
#: is a misspelling of a field, which is what the check is for.
#:
#: Tolerated rather than *accepted*: they are excluded from the rejection but
#: not from the error's list of accepted keys, which would otherwise offer
#: ``factory`` as an answer to a question about a connection field.
#:
#: The tolerance leaves a residual hole, and it is worth naming rather than
#: discovering: ``name`` is an ordinary English word, so
#: ``create(backend="sqlite", name="app.db")`` passes the check and yields
#: ``path=":memory:"`` -- the same "succeeds against the wrong store" ending
#: this check exists to prevent. Narrowing the set is not the answer. A
#: documented resource list writes ``- name: cache`` / ``factory: database``
#: / ``backend: memory`` as one mapping, so ``name`` genuinely travels beside
#: a database config; rejecting it would break the shape the docs teach. The
#: object-graph layer pops these before ``from_dict`` sees them, which is why
#: the hole exists only on the direct-call path.
#:
#: ``class`` is here because it is ``factory``'s *alternative*, not its
#: neighbour: the builder chooses between them in one condition
#: (``if "class" in config or "factory" in config``) and pops whichever it
#: finds. Tolerating one and raising on the other split a single vocabulary
#: down the middle, and the documentation writes the ``class`` half in the
#: same position it writes the ``factory`` half. It was omitted when this set
#: was first enumerated rather than excluded for a reason -- it satisfies both
#: criteria stated then, being no misspelling of any field and no useful
#: answer to a question about one.
_ROUTING_KEYS = frozenset({"backend", "class", "factory", "name", "type"})


@functools.cache
def _accepted_keys(cls: type) -> frozenset[str]:
    """Every input key ``from_dict`` consumes, computed once and cached.

    The dataclass field names, unioned with the ``_INPUT_KEYS`` declared
    anywhere in the MRO. Both halves are class-definition-time facts, so
    the result is stable per class and cached alongside
    :func:`_resolved_hints` and :func:`_interior_sensitive_keys`.

    The MRO walk is what lets a subclass declare only the spellings it
    adds: the sync S3 config names its two pool aliases and still accepts
    the four credential aliases its base normalizes.
    """
    fields: frozenset[str] = frozenset()
    if dataclasses.is_dataclass(cls):
        fields = frozenset(f.name for f in dataclasses.fields(cls))
    declared: frozenset[str] = frozenset()
    for base in cls.__mro__:
        declared |= frozenset(base.__dict__.get("_INPUT_KEYS", ()))
    return fields | declared


@functools.cache
def _key_hints(cls: type) -> Mapping[str, str]:
    """The ``_KEY_HINTS`` declared anywhere in the MRO, the nearest class winning."""
    merged: dict[str, str] = {}
    for base in reversed(cls.__mro__):
        merged.update(base.__dict__.get("_KEY_HINTS", {}))
    return types.MappingProxyType(merged)


@functools.cache
def _required_fields(cls: type) -> tuple[str, ...]:
    """The init fields ``from_dict`` cannot leave out, sorted, computed once.

    A field is required when the constructor takes it and it declares
    neither a ``default`` nor a ``default_factory``. Like
    :func:`_accepted_keys`, a class-definition-time fact, so cached.
    """
    if not dataclasses.is_dataclass(cls):
        return ()
    return tuple(
        sorted(
            f.name
            for f in dataclasses.fields(cls)
            if f.init
            and f.default is dataclasses.MISSING
            and f.default_factory is dataclasses.MISSING
        )
    )


def _config_field_error(message: str, context: dict[str, Any]) -> ConfigFieldError:
    """Build a refusal this module wrote, marked as naming no value.

    The one place this module constructs a
    :class:`~dataknobs_common.exceptions.ConfigFieldError`. The mark is what
    lets a :class:`~dataknobs_common.registry.PluginRegistry` carry the text
    to its caller rather than bound it as a factory's, so a refusal built
    anywhere else would lose its words at the first registry -- leaking
    nothing, and so noticed by nothing. ``message`` and ``context`` must name
    only the class, its fields and the keys the caller wrote, never a value.
    """
    return _value_free(ConfigFieldError(message, context=context))


def _missing_fields_error(cls: type, missing: list[str], *, preamble: str = "") -> ConfigFieldError:
    """The refusal for required fields a mapping leaves out, naming every one.

    CPython's constructor names the first only, in its own words. This names
    the class and all the missing fields, and nothing the caller wrote, so
    the message is safe to show the config's author (see
    :class:`~dataknobs_common.exceptions.ConfigFieldError`).
    """
    names = " and ".join(", ".join(repr(name) for name in missing).rsplit(", ", 1))
    noun = "field" if len(missing) == 1 else "fields"
    return _config_field_error(
        f"{preamble}{cls.__name__} requires the {noun} {names}, which the config does not supply.",
        {"config_class": cls.__name__, "missing": list(missing)},
    )


def unknown_keys_error(
    owner: str,
    unknown: Iterable[str],
    accepted: Iterable[str],
    *,
    hints: Mapping[str, str] | None = None,
) -> ConfigFieldError:
    """The refusal for keys a config does not read, with a likely spelling for each.

    What :meth:`StructuredConfig.from_dict` raises under
    ``_UNKNOWN_KEYS = "raise"``. Public for a constructor that takes its
    settings as open keyword arguments, which has the same typo to catch and
    no config class to catch it.

    The message names ``owner`` and the keys, never a value, so it is safe to
    show the config's author.

    Args:
        owner: What refused the keys, usually a class name.
        unknown: The keys refused.
        accepted: Every key that would have been read.
        hints: Refused spellings mapped to the accepted key each one means,
            as ``_KEY_HINTS``.

    Returns:
        The error, for the caller to raise.
    """
    refused, reads = sorted(unknown), frozenset(accepted)
    return _config_field_error(
        _unknown_keys_message(owner, refused, reads, hints or {}),
        {"config_class": owner, "unknown": refused, "accepted": sorted(reads)},
    )


def _unknown_keys_message(
    owner: str, unknown: list[str], accepted: frozenset[str], hints: Mapping[str, str]
) -> str:
    """Explain rejected keys by naming a likely intended spelling for each.

    The accepted list alone is not enough on the path this guards. The
    caller who wrote ``connection`` gets back a list containing
    ``connection_string`` and has to spot it; a per-key suggestion puts
    the answer beside the question.

    A declared hint (``_KEY_HINTS``) is offered ahead of the near-miss search,
    and only while it names a key the class accepts.
    """
    candidates = sorted(accepted)
    parts: list[str] = []
    for key in unknown:
        hinted = hints.get(key)
        close = (
            [hinted]
            if hinted in accepted
            else difflib.get_close_matches(key, candidates, n=1, cutoff=0.6)
        )
        if not close and key:
            # A short key scores poorly against a longer canonical one
            # (``conn`` against ``connection_string`` scores 0.38, under the
            # 0.6 cutoff), so fall back to a prefix relationship -- which is
            # what an abbreviated or truncated spelling actually is. A longer
            # truncation such as ``connection`` (0.74) never gets here:
            # difflib answers it above.
            #
            # Guarded on a non-empty ``key`` because every candidate starts
            # with the empty string: an empty key would otherwise be told it
            # probably meant whichever field sorts first.
            close = [c for c in candidates if c.startswith(key) or key.startswith(c)][:1]
        parts.append(repr(key) + (f" (did you mean {close[0]!r}?)" if close else ""))
    rendered = ", ".join(candidates) if candidates else "(none)"
    return f"{owner} does not accept {', '.join(parts)}. Accepted keys: {rendered}."


#: The class-level attributes that configure a subclass's *behaviour* rather
#: than describing an instance's data, and the shape each must be declared
#: with. Validated together by :func:`_validate_policy_declaration` because
#: they share a failure mode, not because they share a purpose.
#:
#: Every one of them is consumed directly -- a bare ``==`` comparison, a
#: ``frozenset`` union, an ``in`` test, a ``.items()`` walk -- so a
#: misdeclared value does not fail, it quietly means something else. The
#: shared trap is that ``str`` is itself iterable and itself supports ``in``:
#:
#: * ``_INPUT_KEYS = "connection_string"`` unions in ten single characters,
#:   accepts each of them, and still rejects the alias it was written to
#:   declare -- wrong in both directions at once.
#: * ``_SENSITIVE_FIELDS = "api_key"`` does the same to the redaction set,
#:   and additionally turns the field-name test into a *substring* match, so
#:   an unrelated field named ``key`` is masked while the interior set holds
#:   only letters.
#: * ``_UNKNOWN_KEYS = "Raise"`` compares unequal to ``"raise"`` and so means
#:   ``"ignore"`` -- a class that reads as opted in to the strict policy while
#:   silently running the lenient one.
#:
#: Checked at runtime rather than left to the type checker for the same
#: reason ``_MAX_REDACT_DEPTH`` already is: the subclasses that matter are
#: consumers', and a library cannot assume its consumers run mypy.
_POLICY_SHAPES: Mapping[str, str] = types.MappingProxyType(
    {
        "_UNKNOWN_KEYS": "policy",
        "_INPUT_KEYS": "names",
        "_KEY_HINTS": "mapping",
        "_SENSITIVE_FIELDS": "names",
        "_polymorphic_fields": "mapping",
        "_MAX_REDACT_DEPTH": "depth",
        "_FINGERPRINT_EXCLUDE": "names",
    }
)


def _declared_without_classvar(cls: type, name: str) -> bool:
    """Whether this class annotates ``name`` as something other than a ClassVar.

    ``__init_subclass__`` runs before ``@dataclass``, so this is the only
    moment the mistake is still cheap: without ``ClassVar`` the decorator
    turns a policy attribute into a *field*, and it then shows up in
    ``dataclasses.fields()``, in ``to_dict()``, and -- the reason this is
    more than cosmetic -- in the accepted-key list of the very error
    messages the policy produces.

    An absent annotation is not a finding: the attribute inherits its
    base's ``ClassVar`` declaration, which is how a subclass assigning a
    bare ``_UNKNOWN_KEYS = "raise"`` stays correct.
    """
    # ``object`` rather than typeshed's ``AnnotationForm``: an annotation
    # slot holds whatever was written there -- a string under PEP 563, a
    # type, or a bare special form -- and ``AnnotationForm`` excludes the
    # unsubscripted ``ClassVar`` the next line has to recognize.
    annotation: object = inspect.get_annotations(cls).get(name)
    if annotation is None:
        return False
    if isinstance(annotation, str):
        # ``from __future__ import annotations`` in the defining module, so
        # the annotation arrives unevaluated. Substring rather than parse:
        # it must match ``ClassVar``, ``typing.ClassVar`` and any alias of
        # the two, and a false negative here only declines to complain.
        return "ClassVar" not in annotation
    return annotation is not ClassVar and get_origin(annotation) is not ClassVar


def _hash_written_by_hand_above(cls: type) -> Any:
    """The hash a config above ``cls`` wrote by hand, or ``None``.

    The first class in the MRO whose dict holds ``__hash__`` decides. Every
    ``StructuredConfig`` subclass holds one -- ``None`` from the hook, or a
    hash its body wrote -- so a non-``None`` value found on one was written by
    hand, and is the family's opt-out. A hash from a class outside the family,
    a mixin, is not: the family's answer overrides it, as the generated hash
    used to.

    One exception: a class whose body wrote ``__eq__`` alone holds a hash only
    if its ``@dataclass`` generated one, and is refused for it. Handing that
    hash on would refuse the subclass under the wrong name, so the subclass is
    declared unhashable and the refusal names the class that earned it.
    """
    for owner in cls.__mro__[1:]:
        if "__hash__" in owner.__dict__:
            if (
                owner is StructuredConfig
                or not issubclass(owner, StructuredConfig)
                or owner.__dict__.get(_EQUALITY_WITHOUT_HASH)
            ):
                return None
            return owner.__dict__["__hash__"]
    return None


def _declare_unhashable(cls: type) -> None:
    """Declare a subclass unhashable, unless it or a config above it writes ``__hash__``.

    Runs before the subclass's ``@dataclass``. ``dataclasses`` treats a
    ``__hash__`` already in the class dict as explicit and does not regenerate
    it, so ``None`` written here survives the decorator. Writing it on the base
    alone would not: each subclass's own decorator generates a hash over its
    fields, because the subclass's dict does not hold the base's ``None``.

    A hash a config above this one wrote by hand is written instead (see
    :func:`_hash_written_by_hand_above`). It agrees with the equality it was
    written beside, which a subclass keeps when it is undecorated or decorated
    ``eq=False``. A decorator with ``eq=True`` generates an equality over every
    field, which that hash need not agree with -- an identity hash, or one
    reading a ``compare=False`` field, does not -- so the class is marked for
    :func:`_refuse_disagreeing_hash` to judge.

    A body that defines ``__eq__`` and leaves ``__hash__`` ``None`` -- Python
    writes that ``None`` itself when the body defines ``__eq__`` alone -- is
    marked too. Under ``@dataclass`` with ``eq=True``, ``dataclasses`` reads the
    pair as *implicit* and generates a field hash the new equality does not
    agree with; under ``eq=False``, or with no decorator, the ``None`` stays and
    the class is honest.

    Nothing here can see which decorator follows, so both marks are judged at
    the class's first construction, by what the decorator did.

    A class whose dict already holds ``__dataclass_params__`` is a rebuild,
    not a body: ``@dataclass(slots=True)`` recreates the decorated class from
    its dict, which runs this hook again over the ``__eq__`` the decorator
    generated. Its hash was settled on the first pass, and its marks are in
    the dict it was rebuilt from, so it is left alone.
    """
    if "__dataclass_params__" in cls.__dict__:
        return
    if "__hash__" not in cls.__dict__:
        inherited = _hash_written_by_hand_above(cls)
        # Deliberate: see the docstring. Both codes are mypy objecting to the
        # assignment itself, which is the mechanism.
        cls.__hash__ = inherited  # type: ignore[method-assign]
        if inherited is not None:
            setattr(cls, _INHERITED_HASH, True)
    elif "__eq__" in cls.__dict__ and cls.__dict__["__hash__"] is None:
        setattr(cls, _EQUALITY_WITHOUT_HASH, True)


#: Marks a class whose body defined ``__eq__`` and left ``__hash__`` ``None``.
#: Like the two below, a plain class attribute with no annotation, so
#: ``dataclasses`` never makes it a field, and one ``slots=True`` carries into
#: the class it rebuilds.
_EQUALITY_WITHOUT_HASH = "_structured_config_equality_without_hash"

#: Marks a class handed a hash a config above it wrote by hand.
_INHERITED_HASH = "_structured_config_inherited_hash"

#: Records, in a class's own dict, that it and every class above it were judged
#: and accepted, so its later constructions skip the walk.
_JUDGED = "_structured_config_judged"


def _refuse_disagreeing_hash(cls: type) -> None:
    """Refuse a class whose hash and equality need not agree.

    Called on each construction and paid once per class: a class judged
    acceptable is recorded in its own dict and returns at once after that. A
    refused class is never recorded, so it is refused each time. Every marked
    class in the MRO is judged by its own dict, which holds what its decorator
    did:

    - marked for ``__eq__`` without a hash, and now holding a hash: the
      decorator was ``eq=True`` and generated one over every field;
    - marked for an inherited hash, and now holding an ``__eq__``: the
      decorator was ``eq=True`` and generated an equality the hash was not
      written for.
    """
    if cls.__dict__.get(_JUDGED):
        return
    for owner in cls.__mro__:
        found = owner.__dict__
        if found.get(_EQUALITY_WITHOUT_HASH) and found.get("__hash__") is not None:
            raise TypeError(
                f"{owner.__qualname__} defines __eq__ and no __hash__ of its own, "
                "so its @dataclass generated a hash over every field, which that "
                "__eq__ does not agree with. Define __hash__ consistent with "
                "__eq__; or declare @dataclass(eq=False) to keep this __eq__ and "
                "stay unhashable; or leave __eq__ to the dataclass."
            )
        if found.get(_INHERITED_HASH) and "__eq__" in found:
            source = next(
                above.__qualname__ for above in owner.__mro__[1:] if "__hash__" in above.__dict__
            )
            raise TypeError(
                f"{owner.__qualname__} inherits {source}'s __hash__, written by "
                "hand, but its @dataclass generated an __eq__ over every field, "
                "which that hash need not agree with. Write __hash__ and __eq__ "
                f"in its body; or declare @dataclass(eq=False) to keep {source}'s "
                "equality and its hash together."
            )
    setattr(cls, _JUDGED, True)


def _validate_policy_declaration(cls: type) -> None:
    """Reject a policy attribute this class declares with the wrong shape.

    Only attributes in ``cls.__dict__`` are checked -- an inherited value is
    already known-valid, having been checked when its own class was created.
    """
    for name, shape in _POLICY_SHAPES.items():
        if _declared_without_classvar(cls, name):
            raise ValueError(
                f"{cls.__qualname__}.{name} must be annotated ClassVar; "
                "without it the dataclass decorator makes this policy "
                "attribute a field, and it then appears in fields(), in "
                "to_dict(), and in the accepted-key list of error messages."
            )
        if name not in cls.__dict__:
            continue
        value = cls.__dict__[name]
        if shape == "policy" and value not in ("ignore", "raise"):
            raise ValueError(
                f"{cls.__qualname__}.{name} must be exactly 'ignore' or "
                f"'raise'; got {value!r}. Any other value compares unequal "
                "to 'raise' and so silently selects the lenient policy."
            )
        if shape == "names" and (isinstance(value, str) or not isinstance(value, Iterable)):
            raise ValueError(
                f"{cls.__qualname__}.{name} must be an iterable of names "
                f"(a frozenset), not {value!r}. A bare string is iterable, "
                "so it would be taken apart into one entry per character."
            )
        if shape == "mapping" and not isinstance(value, Mapping):
            raise ValueError(f"{cls.__qualname__}.{name} must be a Mapping; got {value!r}.")
        if shape == "depth" and (
            not isinstance(value, int)
            or isinstance(value, bool)  # a bool is an int but a nonsensical depth
            or value < _DEFAULT_MAX_REDACT_DEPTH
        ):
            raise ValueError(
                f"{cls.__qualname__}.{name} must be an int "
                f">= {_DEFAULT_MAX_REDACT_DEPTH} (the fail-closed floor); "
                f"got {value!r}. The depth bound may be raised for an "
                "unusually deep raw section but never lowered — lowering "
                "reduces credential masking."
            )


# Default (and minimum) safety bound on ``_redact_value`` recursion. Config
# sections are shallow (the deepest known shape nests ~2-3 levels); 6 is ample
# headroom while bounding pathological or cyclic structures. Beyond the bound
# the value renders via the caller's plain ``repr`` — a stop, not an expected
# path. A subclass with an unusually deep raw section may *raise* its effective
# bound via the ``_MAX_REDACT_DEPTH`` ClassVar; it can never go below this floor
# (lowering would reduce credential protection — redaction is fail-closed), a
# constraint enforced in :meth:`StructuredConfig.__init_subclass__`.
_DEFAULT_MAX_REDACT_DEPTH = 6


def _redact_value(value: Any, sensitive_keys: frozenset[str], depth: int, max_depth: int) -> Any:
    """Build a display copy of ``value`` with sensitive interior keys masked.

    Descends into ``Mapping`` and ``list``/``tuple`` values, replacing the
    value under any key in ``sensitive_keys`` (matched case-insensitively and
    exactly, not as a substring) whose value is truthy with ``'***'``, and
    recursing into every other value. A falsy nested credential (``None`` /
    ``""``) renders verbatim — absence is not a secret. Scalars (and anything
    that is not a mapping/sequence) are returned unchanged, so a config with
    no sensitive interior keys renders byte-for-byte as the plain-dataclass
    repr would.

    The real config value is never mutated — the returned copy is for
    ``repr`` only. Recursion stops at ``max_depth`` (the calling config's
    ``_MAX_REDACT_DEPTH``), beyond which ``value`` is returned as-is (the
    caller renders it via plain ``repr``).
    """
    if depth >= max_depth:
        return value
    if isinstance(value, Mapping):
        redacted: dict[Any, Any] = {}
        for k, v in value.items():
            if isinstance(k, str) and k.lower() in sensitive_keys and v:
                redacted[k] = "***"
            else:
                redacted[k] = _redact_value(v, sensitive_keys, depth + 1, max_depth)
        return redacted
    if isinstance(value, list):
        return [_redact_value(v, sensitive_keys, depth + 1, max_depth) for v in value]
    # Only a plain ``tuple`` is rebuilt as a tuple; a ``tuple`` subclass
    # (e.g. a namedtuple) can't be faithfully reconstructed from an iterable,
    # so it is left verbatim rather than risk altering its repr.
    if type(value) is tuple:
        return tuple(_redact_value(v, sensitive_keys, depth + 1, max_depth) for v in value)
    return value


@functools.cache
def _resolved_hints(cls: type) -> Mapping[str, Any]:
    """Cache of ``typing.get_type_hints(cls)``, degrading to ``{}``.

    Because the package uses ``from __future__ import annotations``,
    ``dataclasses.fields(cls)[i].type`` is a *string*; type-aware field
    coercion needs the resolved runtime types. ``get_type_hints`` resolves
    them against the class's module globals. If resolution fails (an
    annotation referencing a name unavailable at runtime — e.g. a
    ``TYPE_CHECKING``-only import), we degrade to ``{}`` so ``from_dict``
    falls back to the pre-coercion pass-through behaviour rather than
    crashing.
    """
    try:
        return get_type_hints(cls)
    except (NameError, TypeError, AttributeError) as exc:
        # An annotation that can't be resolved at runtime — typically a
        # name available only under ``TYPE_CHECKING`` — surfaces as
        # ``NameError``; malformed/incompatible annotations as
        # ``TypeError`` / ``AttributeError``. Degrade to ``{}`` so
        # ``from_dict`` falls back to the pre-coercion pass-through
        # behaviour rather than crashing, and log at debug so the dropped
        # coercion is diagnosable.
        logger.debug(
            "Could not resolve type hints for %s (%s); nested-config "
            "coercion will be skipped for its fields.",
            getattr(cls, "__qualname__", cls),
            exc,
        )
        return {}


def _type_is_coercible(declared: Any) -> bool:
    """True if ``declared`` is (or its type graph contains) a coercible type.

    A type is *coercible* when projecting a raw value onto it can produce a
    typed instance: a ``StructuredConfig`` subclass (rebuilt from its dict
    shape) or an ``Enum`` subclass (rebuilt from its member value). Both
    recurse through container element types and union arms.

    Used as a fast gate in ``from_dict``: a field whose declared type does
    not reference any coercible type is assigned verbatim, preserving the
    flat-projection behaviour for plain scalars (no new objects, identical
    identity for pass-through values). Only fields that actually nest a
    config or an enum incur the recursive coercion path.
    """
    if isinstance(declared, type):
        return issubclass(declared, (StructuredConfig, Enum))
    origin = get_origin(declared)
    if origin is None:
        return False
    return any(_type_is_coercible(arg) for arg in get_args(declared) if arg is not type(None))


def _coerce_field(declared: Any, value: Any) -> Any:
    """Project a raw ``value`` onto its declared field type, recursively.

    Handles the nesting shapes documented on :meth:`StructuredConfig.from_dict`
    — a ``StructuredConfig`` subclass, ``Optional`` of one, and homogeneous
    ``list``/``tuple``/``set``/``dict`` containers of them (including
    ``dict[K, list[SubCfg]]``). Anything that is already a typed instance
    passes through untouched (idempotence), as does any shape the coercion
    rules don't recognise — the dataclass ctor then validates it.
    """
    # Direct ``StructuredConfig`` subclass.
    if isinstance(declared, type) and issubclass(declared, StructuredConfig):
        if isinstance(value, declared):
            return value
        if isinstance(value, Mapping):
            return declared.from_dict(value)
        return value

    # Direct ``Enum`` subclass: map a raw member value (e.g. the string
    # ``"retry"`` loaded from YAML/JSON) to its member. An existing member
    # passes through untouched (idempotence, including ``StrEnum`` /
    # ``IntEnum`` whose members are themselves str/int). An unrecognised
    # value falls through unchanged so the dataclass ctor / ``__post_init__``
    # surfaces it, rather than this raising a less-contextual ``ValueError``.
    if isinstance(declared, type) and issubclass(declared, Enum):
        if isinstance(value, declared):
            return value
        try:
            return declared(value)
        except (ValueError, KeyError):
            return value

    origin = get_origin(declared)
    if origin is None:
        return value

    args = get_args(declared)

    # ``Optional[SubCfg]`` / ``Mode | None``. Only auto-coerce when exactly
    # one non-``None`` arm is coercible (a ``StructuredConfig`` or ``Enum``).
    # A union with several coercible arms is a discriminated/polymorphic
    # shape — selecting among them by inspecting the data is deliberately
    # out of scope here (it belongs in the subsystem registry /
    # object-graph layer), so the value passes through untouched rather
    # than silently binding to whichever arm happens to be declared first.
    if origin in _UNION_ORIGINS:
        if value is None:
            return value
        coercible_arms = [arg for arg in args if arg is not type(None) and _type_is_coercible(arg)]
        if len(coercible_arms) != 1:
            return value
        return _coerce_field(coercible_arms[0], value)

    # ``list``/``tuple``/``set``/``frozenset`` of configs.
    if origin in _SEQUENCE_ORIGINS:
        if not args or not isinstance(value, (list, tuple, set, frozenset)):
            return value
        if origin is tuple and not (len(args) == 2 and args[1] is Ellipsis):
            # Fixed-length tuple: coerce positionally.
            coerced_items = [
                _coerce_field(args[i], v) if i < len(args) else v for i, v in enumerate(value)
            ]
        else:
            elem_type = args[0]
            coerced_items = [_coerce_field(elem_type, v) for v in value]
        # Build the container from the *declared* origin (list/tuple/set/
        # frozenset), not the raw value's type — a JSON list projected onto
        # a ``tuple[...]`` field must come back a tuple.
        return origin(coerced_items)

    # ``dict[K, SubCfg]`` / ``dict[K, list[SubCfg]]``.
    if isinstance(origin, type) and issubclass(origin, Mapping):
        if len(args) != 2 or not isinstance(value, Mapping):
            return value
        val_type = args[1]
        return {k: _coerce_field(val_type, v) for k, v in value.items()}

    return value


def _import_path(obj: Any) -> str | None:
    """``module.qualname`` for a type or function importable by that name, else ``None``.

    A name holding ``<`` -- ``<lambda>``, ``<locals>`` -- belongs to something
    no import can reach, so two such objects could share it and differ.
    """
    qualname = getattr(obj, "__qualname__", None)
    module = getattr(obj, "__module__", None)
    if not isinstance(qualname, str) or not isinstance(module, str) or "<" in qualname:
        return None
    return f"{module}.{qualname}"


def _sort_key(encoded: Any) -> str:
    """Order encoded members by their own encoding, which every member has."""
    return json.dumps(encoded, sort_keys=True, separators=(",", ":"))


#: Numbers Python compares by exact value across types: ``1 == 1.0 ==
#: Decimal("1.00") == Fraction(1) == True``.
_NUMBER_TYPES: tuple[type, ...] = (int, float, decimal.Decimal, fractions.Fraction)


def _encode_number(value: Any, path: str, *, nan: bool = False) -> Any:
    """Encode a number by its exact value, so numbers Python calls equal meet.

    An integral value is its ``int``; any other finite value is its ratio in
    lowest terms; an infinity is its sign. NaN is refused, being unequal to
    itself -- unless ``nan`` is on, when it is a tag of its own: a digest of
    *content* treats two values that both say NaN as saying the same thing,
    which a key for *equality* cannot.
    """
    if (isinstance(value, float) and math.isnan(value)) or (
        isinstance(value, decimal.Decimal) and value.is_nan()
    ):
        if nan:
            return {"nan": 1}
        raise ValueError(
            f"{path} holds NaN, which is unequal to itself, so no key can stand "
            "for it. Leave the field out with _FINGERPRINT_EXCLUDE."
        )
    if isinstance(value, (float, decimal.Decimal)) and value in (math.inf, -math.inf):
        return {"inf": 1 if value > 0 else -1}
    numerator, denominator = value.as_integer_ratio()
    return numerator if denominator == 1 else {"ratio": [numerator, denominator]}


def _encode_temporal(value: Any) -> Any:
    """Encode a date or time so moments Python calls equal meet.

    Aware datetimes compare as instants and aware times by their offset-free
    time of day, so both are reduced to that; naive ones are never equal to
    aware ones, and keep a tag of their own.
    """
    if isinstance(value, datetime.datetime):
        if value.utcoffset() is None:
            return {"datetime": value.isoformat()}
        return {"instant": value.astimezone(datetime.UTC).replace(tzinfo=None).isoformat()}
    if isinstance(value, datetime.date):
        return {"date": value.isoformat()}
    if isinstance(value, datetime.time):
        offset = value.utcoffset()
        if offset is None:
            return {"time": value.isoformat()}
        since_midnight = datetime.timedelta(
            hours=value.hour,
            minutes=value.minute,
            seconds=value.second,
            microseconds=value.microsecond,
        )
        return {"time_utc": (since_midnight - offset) // datetime.timedelta(microseconds=1)}
    delta: datetime.timedelta = value
    return {"timedelta": [delta.days, delta.seconds, delta.microseconds]}


def _encode_path(value: pathlib.PurePath) -> Any:
    """Encode a path as its flavour and the text it compares by.

    A pure and a concrete path of one flavour compare equal, so the class is
    not part of it. A Windows path compares case-insensitively.
    """
    if isinstance(value, pathlib.PureWindowsPath):
        return {"path": ["windows", str(value).lower()]}
    return {"path": ["posix", str(value)]}


def _is_container(value: Any) -> bool:
    """Whether ``value`` holds members, so it can be shared and can hold itself."""
    return isinstance(value, (list, tuple, set, frozenset, Mapping)) or (
        dataclasses.is_dataclass(value) and not isinstance(value, type)
    )


class _EncodeWalk:
    """One digest's walk: an encoding that two values share only if they are equal.

    Strings and lists stay as JSON has them, and a number is its exact value.
    Everything else becomes an object with one tagged key, so no two kinds can
    meet: a mapping is its sorted pairs, a set its sorted members, a tuple its
    members, a nested config or dataclass its type and fields, an enum member
    its type and value, a type or a module-level function its import path, a
    date, path, UUID or byte string the value it compares by.

    **A tree hash.** A container stands inside its parent as
    ``{"node": <digest of its own encoding>}``, so the text hashed for any
    container is its own members, never a subtree spelled out again. ``done``
    maps each container already encoded to its node, so a container reached
    by a second path -- what a YAML anchor builds -- is read once, and the
    work follows the distinct containers a value holds rather than the paths
    to them. A node is a function of the container's value, so a shared
    subtree and an equal copy of it digest alike.

    ``done`` is keyed on the owner and the hook flag too, because those are
    what can make one value encode two ways in a walk: a nested config owns
    its own fields, and a hook's answer is encoded with the hook off. It is
    not keyed on the path, so a hook's answer is reused wherever its value
    occurs; see :meth:`StructuredConfig._fingerprint_value`.

    ``keep`` holds every container ``done`` is keyed on, because an ``id`` is
    unique only among live objects: a hook's answer is garbage once encoded,
    and a later answer taking its ``id`` would otherwise be handed its node --
    a wrong digest, silently. ``active`` holds the ids on the current path, so
    a value that holds itself is refused rather than followed for ever, while
    a container that is merely shared is not. ``asked`` does the same for the
    hook; see :meth:`_hooked`.

    Anything not encoded by value goes to ``owner._fingerprint_value``, and
    what that returns is tagged as its answer and encoded with the hook off,
    so the hook is consulted once per value. With no ``owner`` there is no
    hook, and anything else is refused. ``nan`` tags NaN rather than refusing
    it; see :func:`_encode_number`. A type nothing can import is anything
    else, since its name could be another type's.
    """

    __slots__ = ("active", "asked", "done", "keep", "nan")

    def __init__(self, *, nan: bool) -> None:
        self.nan = nan
        self.active: set[int] = set()
        self.asked: set[tuple[int, type]] = set()
        self.done: dict[tuple[int, int, bool], dict[str, str]] = {}
        self.keep: list[Any] = []

    def digest(self, value: Any, path: str) -> str:
        """The digest of ``value`` as a root: its own node, when it is a container."""
        encoded = self.encode(None, value, path, hook=False)
        if _is_container(value):
            node: str = encoded["node"]
            return node
        return _digest(encoded)

    def encode(self, owner: StructuredConfig | None, value: Any, path: str, *, hook: bool) -> Any:
        if value is None or isinstance(value, str):
            return value
        if isinstance(value, _NUMBER_TYPES):
            return _encode_number(value, path, nan=self.nan)
        if not _is_container(value):
            return self._body(owner, value, path, hook=hook)
        marker = id(value)
        if marker in self.active:
            raise ValueError(f"{path} holds itself, so it has no finite encoding.")
        key = (marker, id(owner), hook)
        node = self.done.get(key)
        if node is not None:
            return node
        self.keep.append(value)
        self.active.add(marker)
        try:
            body = self._body(owner, value, path, hook=hook)
        finally:
            self.active.discard(marker)
        node = {"node": _digest(body)}
        self.done[key] = node
        return node

    def _body(self, owner: StructuredConfig | None, value: Any, path: str, *, hook: bool) -> Any:
        """``value``'s own encoding, its member containers standing as nodes."""
        named = _import_path(type(value))
        if isinstance(value, Enum) and named is not None:
            return {"enum": [named, self.encode(owner, value.value, path, hook=hook)]}
        if isinstance(value, StructuredConfig) and named is not None:
            return {"config": [named, value._fingerprint_fields(self, path)]}
        if dataclasses.is_dataclass(value) and not isinstance(value, type) and named is not None:
            fields = {
                f.name: self.encode(owner, getattr(value, f.name), f"{path}.{f.name}", hook=hook)
                for f in dataclasses.fields(value)
                if f.compare
            }
            return {"dataclass": [named, fields]}
        if isinstance(value, Mapping):
            pairs = [
                [
                    self.encode(owner, k, f"{path}[{k!r}]", hook=hook),
                    self.encode(owner, v, f"{path}[{k!r}]", hook=hook),
                ]
                for k, v in value.items()
            ]
            return {"map": sorted(pairs, key=lambda pair: _sort_key(pair[0]))}
        if isinstance(value, list):
            return [self.encode(owner, v, f"{path}[{i}]", hook=hook) for i, v in enumerate(value)]
        if isinstance(value, tuple):
            return {
                "tuple": [
                    self.encode(owner, v, f"{path}[{i}]", hook=hook) for i, v in enumerate(value)
                ]
            }
        if isinstance(value, (set, frozenset)):
            return {
                "set": sorted(
                    (self.encode(owner, v, f"{path}{{...}}", hook=hook) for v in value),
                    key=_sort_key,
                )
            }
        if isinstance(value, (datetime.date, datetime.time, datetime.timedelta)):
            return _encode_temporal(value)
        if isinstance(value, pathlib.PurePath):
            return _encode_path(value)
        if isinstance(value, uuid.UUID):
            return {"uuid": value.hex}
        if isinstance(value, (bytes, bytearray, memoryview)):
            return {"bytes": bytes(value).hex()}
        if isinstance(value, type) or inspect.isfunction(value):
            ref = _import_path(value)
            if ref is not None:
                return {"ref": ref}
        if hook and owner is not None:
            return self._hooked(owner, value, path, named)
        remedy = (
            "Leave the field out with _FINGERPRINT_EXCLUDE, or encode it by overriding "
            "_fingerprint_value."
            if owner is not None
            else "Hold a value that identifies it instead, such as a name or an import path."
        )
        raise TypeError(
            f"{path} holds {type(value).__name__} {value!r}, which a fingerprint cannot "
            f"identify: it has no import path and no value text. {remedy}"
        )

    def _hooked(self, owner: StructuredConfig, value: Any, path: str, named: str | None) -> Any:
        """The hook's answer for ``value``, tagged as an answer.

        An answer can bring its value round again: a nested config in it
        turns the hook back on. That is a cycle only when **the same hook** is
        asked about the same value again, and since a hook's answer may
        depend only on the value, a hook is its owner's type: an owner of
        that type would answer the same way, so the walk would never end.
        Another config's hook asked about the value is a chain, not a loop,
        and is followed. ``asked`` holds each (value, owner type) pair being
        answered on the current path.

        A container whose encoding ended here -- a dataclass no import
        reaches -- leaves the path while its answer is encoded: the answer is
        another encoding of it, not the container holding itself, and
        ``asked`` is what bounds that walk.
        """
        question = (id(value), type(owner))
        if question in self.asked:
            raise ValueError(
                f"{path} brings its value back to {type(owner).__qualname__}._fingerprint_value, "
                "which would answer it again, so it has no finite encoding."
            )
        answered = owner._fingerprint_value(value, path)
        on_path = _is_container(value)
        self.asked.add(question)
        if on_path:
            self.active.discard(question[0])
        try:
            return {"custom": [named, self.encode(owner, answered, path, hook=False)]}
        finally:
            self.asked.discard(question)
            if on_path:
                self.active.add(question[0])


def _digest(encoded: Any) -> str:
    """SHA-256 of an encoding's canonical text: the one place the digest format lives."""
    text = json.dumps(encoded, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint_value(value: Any, *, path: str = "value") -> str:
    """A stable digest of a value's content, by the encoding configs are keyed with.

    The same canonical encoding :meth:`StructuredConfig.fingerprint` uses, over
    any value rather than a config's fields: two values share a digest when
    Python calls them equal -- mapping and set order, ``1`` against ``1.0``,
    one instant in two time zones -- and differ when their content or their
    kinds differ. Dataclasses, containers, enum members, numbers, dates,
    paths, UUIDs and byte strings are encoded by value, and types and
    module-level functions by import path.

    **A digest of content, not a key for equality**, which is the one place it
    parts from ``fingerprint()``: NaN is encoded as NaN rather than refused,
    because two values that both say NaN hold the same content even though
    neither equals the other. A value holding NaN therefore shares a digest
    with another holding NaN where they would not compare equal.

    **A config is encoded as its own fingerprint encodes it**, its
    ``_fingerprint_value`` hook and ``_FINGERPRINT_EXCLUDE`` included, so
    ``fingerprint_value(cfg) == cfg.fingerprint()`` for any config ``cfg`` that
    holds no NaN. One holding NaN has a digest here and none from
    ``fingerprint()``, which refuses it. A config is tagged as a config, so it
    never shares a digest with a plain value holding the same fields.

    **Equal means as Python compares**, which is the encoding's point and its
    limit as a record of content: ``1``, ``1.0`` and ``True`` share an
    encoding, as do a ``set`` and a ``frozenset`` of the same members, and one
    instant in two time zones. A change between two such values does not move
    the digest.

    **The work follows the distinct containers ``value`` holds**, not the
    paths to them: a subtree reached by several paths -- what a YAML anchor
    builds -- is digested once, and digests as an equal copy of it would.

    Args:
        value: What to digest.
        path: How to name ``value`` in an error, so the refusal names the
            field that holds the offending value.

    Returns:
        Sixty-four hex characters.

    Raises:
        TypeError: ``value`` holds something nothing identifies -- a lambda, a
            bound method, a live client, a class defined inside a function --
            so two such values could share a digest and differ.
        ValueError: ``value`` holds a container that holds itself, a config
            whose ``_fingerprint_value`` answers with something that asks it
            about the same value again, or a config whose
            ``_FINGERPRINT_EXCLUDE`` names something that is not a field.
        RecursionError: ``value`` nests deeper than the interpreter's
            recursion limit allows.
    """
    return _EncodeWalk(nan=True).digest(value, path)


# ``eq=False``: the base has no fields, and an ``__eq__`` generated over none
# would hand every ``eq=False`` subclass an equality under which any two
# instances of one class compare equal. Without it such a subclass compares by
# identity, as ``eq=False`` means on any other dataclass. Subclasses that keep
# the default ``eq=True`` generate their own.
@dataclasses.dataclass(frozen=True, eq=False)
class StructuredConfig:
    """Base class for typed, dict-loadable, frozen configuration dataclasses.

    Subclasses are themselves ``@dataclass(frozen=True)``; this base
    provides auto-derived ``from_dict`` / ``to_dict`` via
    ``dataclasses.fields()`` introspection. Drift between the dataclass
    fields and the dict-shape projection becomes structurally
    impossible — the field set IS the projection.

    Per-class invariants stay in ``__post_init__`` (e.g., validating a
    field is non-empty). Per-class dict-shape normalization (e.g.,
    routing a config dict through
    ``normalize_postgres_connection_config``) goes in
    ``_normalize_dict``; do NOT override ``from_dict``.

    Nested-config composition: ``from_dict`` recurses into a field whose
    declared type is (or contains) a ``StructuredConfig`` subclass —
    ``SubCfg``, ``SubCfg | None``, ``list[SubCfg]``,
    ``tuple[SubCfg, ...]``, ``set[SubCfg]``, ``frozenset[SubCfg]``,
    ``dict[K, SubCfg]``, and ``dict[K, list[SubCfg]]`` are all rebuilt
    from their raw dict shape. Recursion is bounded by the static
    field-type graph (not by runtime data), so a config whose fields are
    all scalars terminates immediately. A field already holding a typed
    instance passes through unchanged. ``Enum``-typed fields coerce the
    same way — a raw member value (``"fast"`` from YAML) becomes its
    member (``Mode.FAST``), through the same container/``| None`` shapes;
    :meth:`to_json_dict` is the symmetric output side. Polymorphic/discriminated
    selection (a section whose concrete type is chosen by a discriminator
    key) is deliberately NOT handled here — that stays in the subsystem
    registry / object-graph layer; type a polymorphic field as its
    abstract sub-config and dispatch in the consumer's factory. A union
    of several concrete sub-configs (``A | B`` where both are
    ``StructuredConfig`` subclasses) is likewise left untouched — only a
    single-config ``SubCfg | None`` is auto-coerced.

    Secret redaction: a subclass carrying a credential-bearing field
    (an API key, a connection string with an embedded password) lists
    those field names in ``_SENSITIVE_FIELDS``::

        _SENSITIVE_FIELDS: ClassVar[frozenset[str]] = frozenset({"api_key"})

    That declaration is the *only* thing required — redaction is
    automatic. A ``__repr__`` that masks every listed field (and renders
    every other field exactly as the dataclass would) is installed on
    each subclass by :meth:`__init_subclass__`, which runs *before* the
    subclass's ``@dataclass`` decorator and writes the repr into the
    subclass ``__dict__`` so the decorator's own ``repr=True`` generation
    is suppressed for it. This sidesteps both failure modes of the naive
    approaches: a dataclass-*generated* repr cannot be redacted, and an
    *inherited* redacting repr would be shadowed by the generated repr of
    any intermediate ``@dataclass`` base in the MRO. A non-empty value of
    a listed field renders as ``'***'``; ``None`` and ``""`` (an unset
    credential) render verbatim, since absence is not a secret.
    ``to_dict`` is deliberately *not* redacted (it must round-trip back
    into an identical config) — redaction is display-only, keeping
    secrets out of logs that interpolate ``repr(config)``, tracebacks,
    and pytest failure output.

    Redaction also descends into raw ``Mapping``/``list`` field values:
    a credential nested inside an intentionally-untyped polymorphic
    section (``vector_store``, ``embedding``, ``llm`` — sections held as
    raw dicts because their schema is owned by another package and
    dispatched by a discriminator key) is masked by *interior key name*.
    The interior key set is ``_DEFAULT_SENSITIVE_KEYS`` (``api_key``,
    ``password``, ``connection_string``, the compound ``*_secret*`` /
    ``*_token`` credential names, and the AWS keys) unioned with the
    class's ``_SENSITIVE_FIELDS`` and any process-global keys registered
    via :func:`register_sensitive_interior_key` — so the known leaks are
    closed with zero per-class configuration. The default set holds only
    unambiguous credential names: the bare generics ``token`` and
    ``secret`` are excluded because a false positive masks a benign key
    inside a third-party opaque section that the consumer can neither
    rename nor remove from the (frozen, add-only) set. Interior matching is
    exact and case-insensitive (a benign ``token_count`` is untouched) and
    truthy-only, depth-bounded, and likewise display-only. The depth bound
    defaults to ``_DEFAULT_MAX_REDACT_DEPTH`` (6, ample for the ~2-3-level
    real shapes); a subclass with an unusually deep raw section may raise it
    via the ``_MAX_REDACT_DEPTH`` ClassVar but never lower it below the floor
    (lowering would shrink the masked region — fail-closed). This is the
    redaction-side complement to the subsystem registries: both dispatch
    on a key-name handle because the section schema is opaque at the
    parent layer. See :func:`_redact_value`.

    A subclass that needs a genuinely custom ``__repr__`` may still
    define one in its body; :meth:`__init_subclass__` leaves an
    explicitly-defined repr untouched.

    Compared field by field, and not hashable. Equality is the base's
    contract -- ``type(cfg).from_dict(cfg.to_dict()) == cfg`` -- and a config
    holding a list or a mapping cannot honour a hash over its fields as well.
    A frozen dataclass with equality on would still generate one, so the type
    would answer :class:`collections.abc.Hashable` True and ``hash()`` would
    raise ``TypeError`` at the first container. ``frozen=False``, the ordinary
    spelling of *equal but not hashable*, is unavailable: a dataclass may not
    unfreeze a frozen base. So :meth:`__init_subclass__` sets ``__hash__`` to
    ``None`` on every subclass before its ``@dataclass`` runs, and the check
    answers False for the whole family, whatever one value happens to hold. A
    subclass that writes ``__hash__`` in its body keeps it and should write
    ``__eq__`` to match. Its own subclasses inherit the two together when they
    keep that equality, undecorated or ``eq=False``, and are refused at their
    first construction when their decorator generates a new one. One that
    writes ``__eq__`` alone keeps it and stays unhashable under ``eq=False``,
    and is refused at its first construction under ``eq=True``, where the
    decorator would pair it with a hash over every field.
    """

    #: Field names masked by :meth:`_redacted_repr`. Empty by default,
    #: so a config with no secrets behaves exactly like a plain
    #: dataclass.
    _SENSITIVE_FIELDS: ClassVar[frozenset[str]] = frozenset()

    #: Maximum interior-redaction recursion depth (see :func:`_redact_value`).
    #: Defaults to the module floor; a subclass with an unusually deep raw
    #: section may *raise* it (``_MAX_REDACT_DEPTH: ClassVar[int] = 8``) but
    #: never lower it below the floor — lowering would reduce credential
    #: protection, which :meth:`__init_subclass__` rejects.
    _MAX_REDACT_DEPTH: ClassVar[int] = _DEFAULT_MAX_REDACT_DEPTH

    #: Maps a raw-dict field name -> the binding name registered in
    #: :data:`config_registries`. Empty by default, so a config with no
    #: polymorphic sections has a no-op :meth:`validate`. String-valued by
    #: design: the parent declares *which registry* governs the field
    #: WITHOUT importing the child config type, so adopting validation adds
    #: no cross-package type-surface coupling — the binding is a string
    #: literal plus a runtime resolver registration in the owning package.
    #: A frozen ``MappingProxyType`` default so an accidental
    #: ``Base._polymorphic_fields[...] = ...`` raises instead of silently
    #: mutating the shared base default for every non-overriding subclass.
    #: See :meth:`validate`.
    _polymorphic_fields: ClassVar[Mapping[str, str]] = types.MappingProxyType({})

    #: What :meth:`from_dict` does with an input key matching no field
    #: after normalization. ``"ignore"`` (the default) discards it, which
    #: is what lets a routing key travel alongside a config. ``"raise"``
    #: rejects it.
    #:
    #: Opt in wherever a discarded key is indistinguishable from an absent
    #: one *and* absence has a working default -- the combination that
    #: makes a typo silent rather than loud. The database backend configs
    #: opt in for exactly that reason: a Postgres config whose keys are all
    #: misspelled reads as "nothing was configured" and connects to
    #: ``localhost``.
    _UNKNOWN_KEYS: ClassVar[Literal["ignore", "raise"]] = "ignore"

    #: Input spellings :meth:`_normalize_dict` consumes that are not
    #: themselves fields -- ``connection_string`` on the Postgres config,
    #: the AWS credential aliases on the S3 ones. Unioned across the MRO by
    #: :func:`_accepted_keys`, so a subclass declares only what it adds.
    #:
    #: Read only when ``_UNKNOWN_KEYS`` is ``"raise"``, and only to widen
    #: what is accepted. A normalizer that removes the key it consumed is
    #: already invisible to the check, so an undeclared alias costs a less
    #: helpful message rather than a wrongly rejected config -- the
    #: declaration is for the error text, and fails safe when it lags.
    _INPUT_KEYS: ClassVar[frozenset[str]] = frozenset()

    #: Spellings this class refuses, mapped to the accepted key each one
    #: means: the name another library uses for the same setting, which no
    #: near-miss search connects to it (``base_url`` for ``api_base``). Read
    #: only when ``_UNKNOWN_KEYS`` is ``"raise"``, and only for the error
    #: text; a spelling to *accept* is ``_normalize_dict``'s business.
    #: Merged across the MRO, so a subclass declares only what it adds. A
    #: hint naming a key the class does not accept is not offered.
    _KEY_HINTS: ClassVar[Mapping[str, str]] = types.MappingProxyType({})

    #: Fields :meth:`fingerprint` leaves out: a callback that does not change
    #: what the config describes, say. Two configs differing only there then
    #: share a fingerprint, which is the point and the risk, so name only
    #: fields that do not decide what is built from the config.
    _FINGERPRINT_EXCLUDE: ClassVar[frozenset[str]] = frozenset()

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        """Refuse a subclass whose hash and equality need not agree.

        The one check that has to wait for the decorator: see
        :func:`_refuse_disagreeing_hash`. The arguments belong to the
        generated ``__init__``, so none is passed on.

        Two things fall outside it. A subclass ``__new__`` that does not call
        this one skips the check, as it skips every base's construction. And
        until a class's first construction, ``issubclass(cls, Hashable)``
        answers by the hash the decorator left, which for a class about to be
        refused is a hash no instance will ever be built to use.
        """
        _refuse_disagreeing_hash(cls)
        return super().__new__(cls)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Install the redacting ``__repr__``, declare the subclass unhashable, and validate.

        Runs at class-creation time, *before* the subclass's
        ``@dataclass`` decorator is applied. Writing ``__repr__`` into the
        subclass ``__dict__`` here makes ``dataclasses``' ``repr=True``
        generation a no-op for it — ``dataclasses._set_new_attribute``
        skips an attribute already present in the class dict — so every
        ``StructuredConfig`` subclass renders through
        :meth:`_redacted_repr` and honours ``_SENSITIVE_FIELDS`` with no
        per-leaf boilerplate. A subclass that defines its own ``__repr__``
        in its body keeps it (it is already in ``cls.__dict__`` when this
        runs). See the class docstring for why neither an inherited repr
        nor the generated one can do this on their own.

        Also enforces the raise-only floor on ``_MAX_REDACT_DEPTH``: a
        subclass may raise its effective interior-redaction depth above the
        module default but never lower it below
        ``_DEFAULT_MAX_REDACT_DEPTH``. Lowering would shrink the masked
        region — a configuration-time reduction of credential protection,
        which redaction's fail-closed posture forbids. A non-int or
        below-floor value raises ``ValueError`` at class definition, so the
        misuse surfaces immediately rather than as a silent leak at repr time.

        That check now generalizes: :func:`_validate_policy_declaration`
        applies the same class-definition-time rejection to every attribute
        in :data:`_POLICY_SHAPES`. They are checked together because they
        fail together -- each is consumed directly enough that a wrong
        shape means something else instead of raising, and ``str`` being
        both iterable and ``in``-testable is the shared way that happens.

        Every subclass is declared unhashable here, by the same mechanism as
        the repr and for the same reason: its own ``@dataclass`` would
        otherwise generate one. See :func:`_declare_unhashable`, and the class
        docstring for why a config is not hashable.
        """
        super().__init_subclass__(**kwargs)
        if "__repr__" not in cls.__dict__:
            # Assigning ``__repr__`` here puts an entry in ``cls.__dict__``
            # *before* the ``@dataclass`` decorator runs, so dataclass sees a
            # user-defined repr and skips generating one — that is what lets the
            # redacting repr win over the generated one.
            # Deliberate: see the comment above. Both codes are mypy
            # objecting to the assignment itself, which is the mechanism.
            cls.__repr__ = StructuredConfig._redacted_repr  # type: ignore[method-assign,assignment]
        # Validate every explicitly-declared policy attribute (an inherited
        # one is already known-valid). ``_MAX_REDACT_DEPTH`` was the first to
        # need this and is now one of five: each is read directly enough that
        # a misdeclaration means something else rather than failing.
        _validate_policy_declaration(cls)
        _declare_unhashable(cls)

    def _redacted_repr(self) -> str:
        """Dataclass-style repr that masks sensitive values, scalar and nested.

        Mirrors the auto-generated dataclass repr for every ``repr=True``
        field, redacting at two levels so credentials never reach logs
        through ``repr(config)`` or an f-string:

        1. **Scalar field-name redaction** — a field whose *name* is in
           ``_SENSITIVE_FIELDS`` and whose value is truthy renders as
           ``'***'`` (the original mechanism). A falsy value (``None`` /
           ``""``) is shown verbatim — an unset credential is not a secret,
           and masking ``""`` would falsely imply one is configured.
        2. **Nested interior-key redaction** — for every other field, the
           value is rendered through :func:`_redact_value`, which descends
           into raw ``Mapping``/``list`` values and masks any interior key in
           the per-class set from :func:`_interior_sensitive_keys`
           (``_DEFAULT_SENSITIVE_KEYS``, the class's ``_SENSITIVE_FIELDS``,
           and any runtime-registered extras — exact, case-insensitive,
           truthy-only). This reaches credentials nested
           inside the intentionally-untyped polymorphic sections
           (``vector_store``/``embedding``/``llm``) that field-name redaction
           alone cannot see — the display-side complement to the subsystem
           registries on the construction side.

        Display-only: the real field values and ``to_dict`` are untouched, so
        round-trip is preserved exactly. ``type(self).__qualname__`` (matching
        the dataclass-generated repr) keeps this a byte-for-byte drop-in for
        configs with no sensitive content. Installed as the ``__repr__`` of
        every subclass by :meth:`__init_subclass__`.
        """
        # mypy reads ``Hashable`` off the *class* attribute ``__hash__`` and
        # finds this dataclass's instance method there, so it judges the
        # class object unhashable. Every class object is hashable; the cache
        # key is the class, not an instance of it.
        sensitive = _interior_sensitive_keys(type(self))  # type: ignore[arg-type]
        max_depth = self._MAX_REDACT_DEPTH
        parts: list[str] = []
        for f in dataclasses.fields(self):
            if not f.repr:
                continue
            value = getattr(self, f.name)
            if f.name in self._SENSITIVE_FIELDS and value:
                rendered: Any = "***"
            else:
                rendered = _redact_value(value, sensitive, 0, max_depth)
            parts.append(f"{f.name}={rendered!r}")
        return f"{type(self).__qualname__}({', '.join(parts)})"

    @classmethod
    def from_dict(cls, config: Mapping[str, Any]) -> Self:
        """Build an instance from a config dict via field introspection.

        Each ``@dataclass`` field on ``cls`` is read from ``config`` by
        name. Fields absent from ``config`` use their declared default
        (or ``default_factory``); a field that declares neither is
        required, and a mapping leaving it out is refused with a
        :class:`~dataknobs_common.exceptions.ConfigFieldError` naming every
        such field, before the constructor is called. A required field
        written as ``None`` is supplied, not missing: some required fields
        are legitimately optional-typed, and only a caller can say that
        ``None`` means absent. Keys in ``config`` that don't match
        any field are ignored — registry-routing keys like
        ``"backend"`` pass through cleanly — unless the class sets
        ``_UNKNOWN_KEYS = "raise"``, in which case an unmatched key is
        a ``ConfigFieldError`` naming it and the accepted spellings. Both
        checks run *after* :meth:`_normalize_dict`, so an alias that method
        translates is accepted, and supplies its field; one it does not is
        what gets reported.

        A field whose declared type is (or contains) a
        ``StructuredConfig`` subclass is rebuilt recursively from its raw
        dict shape (see the class docstring's nested-composition note). A
        field whose declared type is (or contains) an ``Enum`` subclass is
        rebuilt from its member value — so ``{"mode": "fast"}`` loaded from
        YAML/JSON becomes ``Mode.FAST``, not the bare string. An
        unrecognised enum value passes through unchanged (the ctor /
        ``__post_init__`` surfaces it). All other fields are assigned
        verbatim.

        Pre-projection normalization happens in
        :meth:`_normalize_dict`; override that, not ``from_dict``.

        Args:
            config: Source dict. Shallow-copied before normalization;
                the caller's dict is not mutated.

        Returns:
            A new ``cls`` instance with fields populated from
            ``config`` (and defaults where keys are absent).

        Raises:
            ConfigFieldError: When ``config`` leaves out a required field,
                or carries a key the class does not read under
                ``_UNKNOWN_KEYS = "raise"``. Raised for a nested
                ``StructuredConfig`` section too, naming the nested class.
                It is both a ``ValidationError`` and a ``ValueError``. The
                unknown-key check runs first, so a misspelt required field is
                reported as the misspelling, with the field it was near.
        """
        normalized = cls._normalize_dict(dict(config))
        if cls._UNKNOWN_KEYS == "raise":
            # After normalization, because that is where an accepted alias
            # becomes a field name. Checking the caller's dict instead would
            # reject every spelling ``_normalize_dict`` exists to translate.
            accepted = _accepted_keys(cls)  # type: ignore[arg-type]  # see _redacted_repr
            # Before the sort and the suggestion, both of which fail on a key
            # that is not a string -- and YAML 1.1 hands one over for an
            # unquoted `yes:`, `on:` or `null:`.
            non_string = [repr(key) for key in normalized if not isinstance(key, str)]
            if non_string:
                raise _config_field_error(
                    f"{cls.__name__} reads string keys, and the config carries "
                    f"{len(non_string)} key(s) that are not a string: "
                    f"{', '.join(non_string)}. YAML reads an unquoted `yes:`, `on:` "
                    f"or `null:` as a boolean or null; quote the key.",
                    {"config_class": cls.__name__, "non_string_keys": non_string},
                )
            unknown = sorted(
                key for key in normalized if key not in accepted and key not in _ROUTING_KEYS
            )
            if unknown:
                raise unknown_keys_error(
                    cls.__name__,
                    unknown,
                    accepted,
                    hints=_key_hints(cls),  # type: ignore[arg-type]  # see _redacted_repr
                )
        # Before the constructor, which would name only the first and in its
        # own words: a ``TypeError`` for what is an authoring error.
        missing = [
            name
            for name in _required_fields(cls)  # type: ignore[arg-type]  # see _redacted_repr
            if name not in normalized
        ]
        if missing:
            raise _missing_fields_error(cls, missing)
        hints = _resolved_hints(cls)  # type: ignore[arg-type]  # see _redacted_repr
        kwargs: dict[str, Any] = {}
        for f in dataclasses.fields(cls):
            if f.name not in normalized:
                continue
            declared = hints.get(f.name)
            value = normalized[f.name]
            if declared is not None and _type_is_coercible(declared):
                kwargs[f.name] = _coerce_field(declared, value)
            else:
                kwargs[f.name] = value
        return cls(**kwargs)

    @classmethod
    def accepts(cls, key: str) -> bool:
        """Whether :meth:`from_dict` will consume ``key`` rather than drop it.

        The question a caller composing a config for a backend it does not
        know statically has to be able to ask. Under
        ``_UNKNOWN_KEYS = "raise"`` an unrecognised key is an error, so a
        caller supplying an optional key -- a default table name that only
        the SQL backends have -- must be able to check first rather than
        guess and be right for half the backends.

        Args:
            key: The input spelling to test.

        Returns:
            True when ``key`` is a declared field or a declared
            ``_INPUT_KEYS`` alias, at any point in the MRO. Routing keys
            (``backend``, ``type``, ...) are deliberately not included:
            they are tolerated by ``from_dict`` but they are the
            object-graph layer's vocabulary, not this config's surface.
        """
        return key in _accepted_keys(cls)  # type: ignore[arg-type]  # see _redacted_repr

    @classmethod
    def _normalize_dict(cls, raw: dict[str, Any]) -> dict[str, Any]:
        """Per-class hook for dict-shape normalization before projection.

        Default identity. Override when the input dict's shape differs
        from the field set (e.g., Postgres backends that accept
        ``DATABASE_URL`` and ``POSTGRES_*`` env-var fallbacks and need
        to be routed through ``normalize_postgres_connection_config``
        before field projection).

        The argument is a shallow copy of the caller's dict — overrides
        may mutate it freely.

        **An override in a class with ``_UNKNOWN_KEYS = "raise"`` must
        remove every input key it consumes.** The unknown-key check runs
        after this method, on what it returns, so a consumed key left in
        place is reported as unrecognised and a previously-working config
        starts failing. Every override in the tree does remove its keys
        today, which is what makes an *undeclared* ``_INPUT_KEYS`` alias
        cost only a less helpful message rather than a wrongly rejected
        config — but that is a property of these implementations, not
        something the base can enforce, so it is stated here as a
        requirement on the next one.
        """
        return raw

    @classmethod
    def merge_inputs(cls, config: Mapping[str, Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        """The one input a consumer's mapping and keyword arguments make.

        :class:`StructuredConfigConsumer` calls this before :meth:`from_dict`
        when it is given both. The default is a plain merge in which a keyword
        replaces the mapping's value for the same key.

        Override it when one key can mean two things depending on its value.
        The merge happens before :meth:`_normalize_dict` sees the input, so
        under the default a keyword replaces the mapping's value even when the
        two would have landed on different fields. An override can normalise
        each side first and so keep both.

        Args:
            config: The mapping the consumer was given.
            kwargs: The keyword arguments it was given.

        Returns:
            One input dict, for :meth:`from_dict`.
        """
        return {**config, **kwargs}

    def to_dict(self) -> dict[str, Any]:
        """Symmetric serialization. Delegates to ``dataclasses.asdict``.

        Round-trip property: ``type(cfg).from_dict(cfg.to_dict()) == cfg``
        holds for flat configs and for nested configs alike. ``asdict``
        recurses into nested dataclasses and ``from_dict`` recurses back
        into the matching field types (see the class docstring's
        nested-composition note), so the two are symmetric for every
        statically-typed nesting shape. Verified by
        :func:`dataknobs_common.testing.assert_structured_config_roundtrip`.

        This is the *in-process* serialization: ``Enum`` fields render as
        their members (not their ``.value``) and any live callables/types
        round-trip by identity, so the output is not necessarily
        JSON-serialisable. Note that ``IntEnum`` / ``StrEnum`` members *are*
        instances of their ``int`` / ``str`` base and so survive
        ``json.dumps`` as-is; only a plain ``Enum`` member is non-native.
        Use :meth:`to_json_dict` when any field may hold a plain ``Enum``
        (or when the field type is uncertain) and you need a dict that
        survives ``json.dumps`` and reloads via ``from_dict``.
        """
        return dataclasses.asdict(self)

    def to_json_dict(self) -> dict[str, Any]:
        """JSON-serialisable projection: like :meth:`to_dict`, enums as values.

        Identical to :meth:`to_dict` except every ``Enum`` member (at any
        nesting depth, including inside list/tuple/dict containers and
        nested configs) is replaced by its ``.value``. Because
        :meth:`from_dict` coerces those raw values back to members, the
        round-trip property holds through JSON too:
        ``type(cfg).from_dict(json.loads(json.dumps(cfg.to_json_dict()))) == cfg``
        — for configs whose remaining field values are JSON-native.

        Configs carrying live callables or ``type`` objects (e.g. a
        ``fallback_function`` hook or an exception-type list) still hold
        those verbatim and are no more JSON-serialisable here than via
        :meth:`to_dict`; enum normalisation is the one transformation this
        adds. ``set`` / ``frozenset`` fields are likewise left untouched
        (JSON has no set type). Delegates the enum normalisation to the
        shared :func:`dataknobs_common.serialization.jsonify` utility.
        """
        # ``jsonify`` walks arbitrary containers and so is declared Any;
        # this method is where the mapping shape is promised.
        jsonified: dict[str, Any] = jsonify(dataclasses.asdict(self))
        return jsonified

    def fingerprint(self) -> str:
        """A stable key for this config: its class and the values of its fields.

        A config is not hashable, so it cannot key a dict, a set or an
        ``lru_cache`` itself. Key by this instead. It is the SHA-256 of a
        canonical encoding of the config's class and fields, so it:

        - is shared by two configs of one class whose fields hold equal
          values, as Python compares them: set and mapping order, ``1``
          against ``1.0``, one instant in two time zones;
        - differs for configs whose class or field values differ, including
          two classes holding the same values and a key against its spelling
          as a string;
        - is stable across processes, for the same version of this package;
        - does not contain a credential in the config, though a digest of a
          guessable one can be brute-forced, so it is no place to publish one.

        It follows the field values, which is what the generated equality
        compares, and not an ``__eq__`` written by hand or the identity
        ``eq=False`` gives: two such configs holding equal values share it
        though they compare unequal. Nor can it follow an equality that is
        not transitive, such as an ``OrderedDict``'s order against a plain
        ``dict``.

        Nested configs, plain dataclasses, containers, enum members, numbers,
        dates, paths, UUIDs and byte strings are encoded by value. Types and
        module-level functions are encoded by import path. Anything else -- a
        lambda, a bound method, a live client, a class defined inside a
        function -- goes to :meth:`_fingerprint_value`, which refuses it with
        ``TypeError`` naming the field unless a subclass encodes it: nothing
        else identifies it, and two such values could share a key and differ.
        A field equality ignores (``compare=False``) is left out, as are the
        names in ``_FINGERPRINT_EXCLUDE``.

        The work follows the distinct containers the fields hold, not the
        paths to them, so a subtree held in several places is digested once.

        Returns:
            Sixty-four hex characters.

        Raises:
            TypeError: A field holds a value nothing identifies, or the
                config's own class is defined inside a function.
            ValueError: A field holds NaN or a container that holds itself,
                ``_fingerprint_value`` answers with something that asks it
                about the same value again, or ``_FINGERPRINT_EXCLUDE`` names
                something that is not a field.
        """
        named = _import_path(type(self))
        if named is None:
            raise TypeError(
                f"{type(self).__qualname__} is defined inside a function, so no "
                "import reaches it and another class of that name could share "
                "its fingerprint. Define it at module level."
            )
        return _EncodeWalk(nan=False).digest(self, type(self).__name__)

    def _fingerprint_fields(self, walk: _EncodeWalk, path: str) -> dict[str, Any]:
        """This config's fields, encoded, without the ones its equality or policy leaves out.

        ``walk`` is the digest this config is nested in, so its memo and its
        ``nan`` mode reach the fields: a config inside :func:`fingerprint_value`
        tags NaN as the rest of that value does, and :meth:`fingerprint`
        refuses it.
        """
        fields = {f.name: f for f in dataclasses.fields(self)}
        unknown = sorted(set(self._FINGERPRINT_EXCLUDE) - fields.keys())
        if unknown:
            raise ValueError(
                f"{type(self).__qualname__}._FINGERPRINT_EXCLUDE names {unknown}, "
                f"which are not fields. Fields: {sorted(fields)}."
            )
        return {
            name: walk.encode(self, getattr(self, name), f"{path}.{name}", hook=True)
            for name, f in fields.items()
            if f.compare and name not in self._FINGERPRINT_EXCLUDE
        }

    def _fingerprint_value(self, value: Any, path: str) -> Any:
        """Encode a value :meth:`fingerprint` cannot identify on its own.

        Override to fingerprint a value type of this config's own, returning
        something the default encoding accepts -- usually a string that
        identifies the value. Defer to ``super()`` for anything else. The
        default refuses.

        What this returns is kept apart from a plain value: an endpoint
        encoded as its URL does not share a key with that URL held as a
        string. It is tagged with the value's type when an import reaches the
        type; when none does, as for a class defined inside a function, the
        answer has to tell such types apart itself. It is encoded without
        consulting this method again.

        **The answer may depend only on ``value``.** A digest reads a shared
        container once, so the answer given at one place a value occurs
        stands for every place it occurs. ``path`` is for the error message.
        It is also how a loop is told from a chain: an answer that asks a
        config of this class about the same value again is refused as a loop,
        even when that config's own state would have answered differently.

        Args:
            value: The value, from a field or from inside one.
            path: Where it is, as ``Class.field[key]``, for the error message.
        """
        raise TypeError(
            f"{path} holds {type(value).__name__} {value!r}, which a fingerprint "
            "cannot identify: it has no import path and no value text. Leave the "
            "field out with _FINGERPRINT_EXCLUDE, or encode it by overriding "
            "_fingerprint_value."
        )

    def validate(self) -> None:
        """Validate polymorphic raw-dict sections by dry-run construction.

        ``from_dict`` is deliberately tolerant: it ignores keys that match
        no field (registry-routing keys like ``backend`` pass through) and
        does not look inside a raw-dict section whose schema is owned by
        another package. ``validate`` is the opt-in companion that closes
        that gap *without constructing the runtime objects* — the use case
        is the gap between parse and construction (CI config-linting,
        write-time validation in a multi-tenant config store, config
        editors). A flow that builds the object immediately after parsing
        already gets a fast failure from the construction factory; this is
        for flows that parse but do not (yet) build.

        For each field named in :attr:`_polymorphic_fields` whose value is
        a non-empty mapping (or a list/tuple of mappings), the concrete
        config class is resolved via :data:`config_registries` and its
        ``from_dict`` is called purely to surface field-level errors — the
        result is discarded (the field stays a raw dict). The dry-run child
        is then itself validated, so a single ``parent.validate()``
        validates the whole polymorphic tree (e.g. a bot config's
        knowledge-base section down to its vector-store section).
        Statically-typed nested ``StructuredConfig`` fields are likewise
        recursed into, so the same single call covers typed nesting too.

        Behavior:

        * ``_polymorphic_fields`` empty (a non-adopter) — no-op.
        * a section value that is empty (``{}`` / ``None``) — skipped
          (it is the default-constructible / ``from_components`` path).
        * the binding name has no registered resolver — skipped with a
          ``logger.debug`` (best-effort: the cause is import order, and the
          test-time guard
          :func:`dataknobs_common.testing.assert_polymorphic_bindings_resolve`
          catches genuine wiring drift in CI rather than at runtime).
        * the resolver returns ``None`` (an unknown discriminator value) —
          raises :class:`~dataknobs_common.exceptions.ConfigurationError`.
          This is the headline win: a typo'd discriminator is caught at
          config-lint time, not at first use.
        * the resolver returns :data:`SKIP_VALIDATION` (the discriminator is
          recognized but the variant exposes no typed config — e.g. a
          bare-callable backend with no ``CONFIG_CLS``) — skipped with a
          ``logger.debug``, never raised. Rejecting a valid, constructible
          backend's config would be a false positive, so this stays
          fail-soft like the unregistered-binding case.
        * the resolver returns a config class — its ``from_dict`` runs
          (surfacing any field-level error from the child's
          ``__post_init__``) and the built child is validated recursively.

        Does not mutate ``self`` and never auto-runs inside ``from_dict``
        or construction — adopters/tools opt in by calling
        ``Cfg.from_dict(raw).validate()``.

        Raises:
            ConfigurationError: If a polymorphic section's discriminator
                names no known variant. Field-level errors from a child
                config's own validation (e.g. a ``ValueError`` from its
                ``__post_init__``) propagate unchanged.
        """
        self._validate(set())

    def _validate(self, visited: set[int]) -> None:
        """Recursive worker for :meth:`validate` with a cycle guard.

        ``visited`` tracks the ``id()`` of every persistent, statically-typed
        nested instance reached from the original ``self``, so a config object
        graph that shares a child instance via multiple paths (or, defensively,
        a cycle built outside ``from_dict``) is validated once instead of
        recursing without bound. The ephemeral dry-run children built inside
        :meth:`_validate_polymorphic_section` deliberately do NOT share this
        set: each starts a fresh ``validate()`` scope, because a discarded
        child's ``id()`` can be reused by the next one and a shared set would
        then skip a section that must be validated.
        """
        marker = id(self)
        if marker in visited:
            return
        visited.add(marker)
        for field_name, binding in self._polymorphic_fields.items():
            value = getattr(self, field_name, None)
            if isinstance(value, Mapping):
                self._validate_polymorphic_section(field_name, binding, value)
            elif isinstance(value, (list, tuple)):
                for element in value:
                    if isinstance(element, Mapping):
                        self._validate_polymorphic_section(field_name, binding, element)
        # Recurse through statically-typed nested ``StructuredConfig``
        # fields (and their containers) so one ``parent.validate()`` covers
        # the whole config tree, not only the polymorphic raw-dict sections.
        for f in dataclasses.fields(self):
            if f.name in self._polymorphic_fields:
                continue
            self._validate_nested(getattr(self, f.name, None), visited)

    @staticmethod
    def _validate_nested(value: Any, visited: set[int]) -> None:
        """Recurse :meth:`validate` into nested ``StructuredConfig`` values."""
        if isinstance(value, StructuredConfig):
            value._validate(visited)
        elif isinstance(value, (list, tuple, set, frozenset)):
            for element in value:
                if isinstance(element, StructuredConfig):
                    element._validate(visited)
        elif isinstance(value, Mapping):
            for element in value.values():
                if isinstance(element, StructuredConfig):
                    element._validate(visited)

    def _validate_polymorphic_section(
        self, field_name: str, binding: str, raw: Mapping[str, Any]
    ) -> None:
        """Dry-run-build one polymorphic section to surface its errors.

        See :meth:`validate` for the full contract. Resolves the section's
        config class via :data:`config_registries`, builds it from ``raw``
        purely to validate (discarding the result), and recurses into the
        built child so the whole tree is checked.
        """
        if not raw:
            return
        resolver = config_registries.get_optional(binding)
        if resolver is None:
            logger.debug(
                "No config resolver registered for binding %r (field "
                "%s.%s); skipping validation of this section. Import the "
                "package that owns the binding to register its resolver.",
                binding,
                type(self).__name__,
                field_name,
            )
            return
        config_cls = resolver(raw)
        # ``isinstance`` rather than ``is SKIP_VALIDATION``: identity against a
        # module singleton does not narrow the union, so the sentinel arm
        # survived to the ``from_dict`` call below.
        if isinstance(config_cls, _SkipValidation):
            logger.debug(
                "Resolver for binding %r recognizes the discriminator in "
                "field %s.%s but exposes no typed config; skipping validation "
                "of this section.",
                binding,
                type(self).__name__,
                field_name,
            )
            return
        if config_cls is None:
            raise ConfigurationError(
                f"{type(self).__name__}.{field_name}: this configuration "
                f"does not match any variant registered for '{binding}'; "
                "check the section's discriminator key (e.g. 'backend' / "
                "'provider').",
                context={
                    "config": type(self).__name__,
                    "field": field_name,
                    "binding": binding,
                    "section_keys": sorted(str(k) for k in raw),
                },
            )
        # Dry-run build to surface field-level errors, then recurse. The
        # built child is discarded — the field stays a raw dict, so
        # round-trip and construction paths are unaffected.
        config_cls.from_dict(raw).validate()


# The base answers the hashability check as every subclass does. Assigned here
# rather than written in the class body, because mypy reads a body
# ``__hash__ = None`` as the base's declared type, and every subclass that
# writes its own ``__hash__`` would then fail ``[override]``. Same directive as
# the assignment in ``_declare_unhashable``.
StructuredConfig.__hash__ = None  # type: ignore[method-assign,assignment]

# ``registry`` is imported above and cannot import this module back, so its
# ``PluginConfig`` names this class as a forward reference. Handing the class
# over here, once it exists, is what resolves it.
_bind_structured_config(StructuredConfig)

ConfigT = TypeVar("ConfigT", bound=StructuredConfig)


class _SkipValidation:
    """Sentinel type for :data:`SKIP_VALIDATION` (see it for semantics).

    Enforced as a singleton: ``validate`` distinguishes the sentinel with an
    ``is SKIP_VALIDATION`` identity check, so a second instance would silently
    fall through to the ``None`` (unknown-discriminator → raise) branch. The
    ``__new__`` guard makes ``_SkipValidation()`` impossible once the module
    constant exists, so the only way to obtain one is the public
    :data:`SKIP_VALIDATION`. This type is private; to annotate a resolver's
    return, use the public :data:`ConfigClassResolution` alias rather than
    importing this name.
    """

    __slots__ = ()
    _instance: ClassVar[_SkipValidation | None] = None

    def __new__(cls) -> Self:
        if cls._instance is not None:
            raise TypeError(
                "Use the SKIP_VALIDATION singleton; do not instantiate _SkipValidation directly."
            )
        instance = super().__new__(cls)
        cls._instance = instance
        return instance

    def __repr__(self) -> str:
        return "SKIP_VALIDATION"


#: Sentinel a :data:`ConfigClassResolver` returns to mean "I recognize this
#: section's discriminator, but it has no typed :class:`StructuredConfig` to
#: validate against — skip it (do not raise)." This is distinct from a ``None``
#: return, which means "unknown discriminator" and *does* raise. The case
#: arises for construction registries that accept bare-callable backends (no
#: ``CONFIG_CLS`` to read): such a backend is valid and constructible, so
#: rejecting its config at :meth:`StructuredConfig.validate` time would be a
#: false positive. It arises a second way, for registries whose plugins have
#: optional drivers: a variant this installation cannot build *and* cannot
#: import has no class to read a schema off, though it is a real variant and
#: its section is not a typo. Whether a config is well-formed is a property
#: of the config rather than of the machine checking it, so the discriminator
#: is accepted and the fields go unchecked — the weaker of the two answers,
#: and the only honest one when the schema is genuinely unreachable.
#: Skipping keeps ``validate`` fail-soft — the same posture it takes for an
#: unregistered binding or an empty section — while preserving the
#: typo-catching ``None`` → raise path.
SKIP_VALIDATION: _SkipValidation = _SkipValidation()


#: The result a :data:`ConfigClassResolver` produces (its return type): the
#: concrete :class:`StructuredConfig` subclass that validates the section;
#: ``None`` when the discriminator names no known variant (surfaced by
#: :meth:`StructuredConfig.validate` as a
#: :class:`~dataknobs_common.exceptions.ConfigurationError`); or
#: :data:`SKIP_VALIDATION` when the discriminator *is* recognized but exposes no
#: typed config to check -- because the variant has none, or because its class
#: cannot be imported here (skipped, not raised). Exported so a resolver function
#: can annotate its return without importing the private :class:`_SkipValidation`
#: sentinel type.
ConfigClassResolution = type[StructuredConfig] | _SkipValidation | None

#: A resolver maps a polymorphic section's raw dict to a
#: :data:`ConfigClassResolution`. A resolver MUST delegate to the section's own
#: construction registry (e.g. read ``CONFIG_CLS`` off the registered store
#: class) rather than holding an independent discriminator→type table, so
#: validation and construction cannot drift.
ConfigClassResolver = Callable[[Mapping[str, Any]], ConfigClassResolution]

#: Process-global registry of section resolvers, keyed by binding name (the
#: value side of a :attr:`StructuredConfig._polymorphic_fields` entry). The
#: registry-of-registries seam: ``dataknobs-common`` owns it but cannot
#: populate it, depending on no sibling package, so each package that owns a
#: polymorphic section registers its resolver eagerly at import (e.g.
#: ``dataknobs-data`` registers ``"vector_store"``). The string binding plus a
#: runtime registration is what keeps adoption coupling-free — a parent config
#: names the registry without importing the child config type.
config_registries: Registry[ConfigClassResolver] = Registry("config_section_resolvers")


@functools.cache
def _hook_keyword_spec(func: Callable[..., Any]) -> tuple[bool, frozenset[str]]:
    """Keyword-binding spec for a collaborator hook (``_ainit`` / ``_adopt_components``).

    Returns ``(accepts_var_keyword, bindable_names)`` for the unbound hook
    function. ``self`` and positional-only / var-positional params are
    excluded; ``bindable_names`` lists only the parameters a caller can
    supply by keyword. Cached per function (one per consumer class).

    A callable whose signature can't be introspected degrades to
    ``(True, frozenset())`` so delivery falls back to the historical
    pass-everything behaviour rather than silently dropping collaborators.
    (When ``accepts_var_keyword`` is ``True`` the ``names`` set is unused —
    :func:`_components_for_hook` passes everything — so this fallback is
    intentionally indistinguishable from a genuine ``**kwargs`` hook.)
    """
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return True, frozenset()
    accepts_var_keyword = False
    names: set[str] = set()
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            accepts_var_keyword = True
        elif param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            names.add(name)
    return accepts_var_keyword, frozenset(names)


def _components_for_hook(func: Callable[..., Any], components: Mapping[str, Any]) -> dict[str, Any]:
    """Select the collaborators a hook can bind by keyword.

    Delivers every component when the hook declares ``**kwargs``; otherwise
    only those whose names match a keyword-bindable parameter. A no-arg
    hook (``_ainit(self)``) receives ``{}``. Either way the full set stays
    on ``self.components`` — this governs only the convenience keyword
    delivery, so a hook that narrows or omits the collaborator parameters
    cannot be crashed by an injected component it does not declare. (A hook
    that declares a collaborator param *without* a default still fails the
    zero-injection path; that drift is pinned by
    :func:`dataknobs_common.testing.assert_structured_config_consumer`.)
    """
    if not components:
        return {}
    accepts_var_keyword, names = _hook_keyword_spec(func)
    if accepts_var_keyword:
        return dict(components)
    selected = {k: v for k, v in components.items() if k in names}
    if len(selected) != len(components):
        # A collaborator the caller injected is not declared by the hook
        # (commonly a misspelled parameter name). It stays on
        # ``self.components`` but is not delivered to the hook — log at
        # debug so the silent drop is diagnosable, mirroring the
        # hint-resolution degrade in ``_resolved_hints``.
        dropped = sorted(set(components) - selected.keys())
        logger.debug(
            "Hook %s does not declare injected collaborator(s) %s; they "
            "remain on self.components but are not delivered to the hook.",
            getattr(func, "__qualname__", func),
            dropped,
        )
    return selected


class StructuredConfigConsumer(Generic[ConfigT]):
    """Mixin for classes constructed from a ``StructuredConfig`` subclass.

    Provides:

    - ``__init__(config: ConfigT | Mapping | None, **kwargs)`` with
      built-in typed/loose/None dispatch. Mixing typed ``config=``
      with loose ``**kwargs`` raises ``TypeError``. Calls
      ``super().__init__()`` so the mixin composes into a cooperative
      multiple-inheritance hierarchy (data backends, vector stores).
    - ``cls.from_config(config, **components) -> Self`` classmethod that
      runs the input through ``CONFIG_CLS.from_dict`` (when given a
      Mapping) then ``cls``.
    - ``cls.from_config_async(config, **components) -> Self`` classmethod:
      the same sync assembly followed by ``await obj._ainit(...)`` with
      signature-aware collaborator delivery — the canonical entry point
      for consumers whose initialization is asynchronous (DBs that connect
      eagerly, LLM-backed bots, KB warmup).
    - ``cls.from_components(config=None, **collaborators) -> Self``
      classmethod for the dual-input shape: assemble from pre-built
      collaborators (skipping the config-driven build) instead of from
      config alone.
    - ``self.config: ConfigT`` typed read-only property — the one
      ``config`` notion across every adopter.
    - ``self.components: Mapping[str, Any]`` read-only view of injected
      collaborators (empty for config-only construction).
    - ``_setup()`` sync hook called after ``self._config`` is
      established; ``_ainit(**components)`` async hook called by
      ``from_config_async`` after ``_setup``; ``_adopt_components(**…)``
      sync hook called by ``from_components``.

    Collaborator injection:

    The construction contract distinguishes two kinds of inputs.
    *Config* (scalar knobs, nested sub-configs) flows through
    ``CONFIG_CLS`` and lands on ``self.config``. *Injected collaborators*
    are objects the orchestrating parent supplies — a shared knowledge
    base threaded into several strategies, a bot's main LLM passed as a
    memory fallback, a pre-built store for a test. They are NOT config
    data and never enter ``self.config``; they travel through the
    keyword ``components``/``collaborators`` channel and land on
    ``self.components``, with async consumers receiving them as ``_ainit``
    keyword arguments. The collaborator-free call sites
    (``from_config(config)``, ``cls(config)``) are unchanged.

    Subclass requirements:

    - Set ``CONFIG_CLS: ClassVar[type[ConfigT]]`` to the concrete
      ``StructuredConfig`` subclass.
    - Implement ``_setup()`` (sync) and/or ``_ainit()`` (async) for
      derived-attribute computation, connection placeholders, async
      collaborator construction, etc. (Both default to no-ops.) Hook
      delivery is signature-aware: an ``_ainit`` (or
      ``_adopt_components``) override receives only the collaborators it
      declares (or all, if it declares ``**kwargs``), so a no-arg or
      narrowly-typed override is never crashed by an undeclared injected
      collaborator. A consumed collaborator should be declared
      keyword-only with a default
      (``async def _ainit(self, *, knowledge_base=None, **_: Any)``) so the
      zero-injection path is safe.
    - When mixing in alongside other bases, list
      ``StructuredConfigConsumer`` **first** so its ``__init__`` is the
      construction entry point; the remaining bases must accept
      ``__init__()`` with no required args (expose ``_setup``, not a
      competing config ctor).
    - Do NOT override ``__init__`` to re-implement dispatch — that
      duplication is exactly what this mixin eliminates. The one
      legitimate exception is preserving a back-compat positional
      shortcut (see ``PostgresEventBus`` for an example).

    Async-canonical construction:

    ``from_config_async`` is the canonical entry point for an object
    whose initialization is asynchronous; it is the only path that runs
    :meth:`_ainit`. ``from_config`` stays synchronous on this base and
    never runs ``_ainit`` — synchronous construction is opt-in to the
    sync lifecycle only. An object whose canonical construction is async
    AND that must keep a public ``await X.from_config(...)`` API may
    override ``from_config`` to a one-line async delegator — the blessed
    counterpart to the ``__init__`` back-compat exception above::

        @classmethod
        async def from_config(cls, config, **components) -> Self:
            return await cls.from_config_async(config, **components)

    This is not a divergence: it routes straight through
    ``from_config_async``, so ``_coerce_config``, ``__init__(config)``,
    ``_setup``, and ``_ainit`` all run. A consumer with explicit
    injection kwargs keeps them and forwards them as components (e.g. a
    bot threading its main LLM and middleware through). Note the
    footgun: an async ``from_config`` override *removes* the synchronous
    half-built path for that class — ``X.from_config(...)`` now returns a
    coroutine — which is exactly what an async-built object wants. A
    caller that forgets the ``await`` is not left without a signal: a
    static type checker flags any use of the result as an instance (its
    inferred type is ``Coroutine[..., Self]``, not ``Self``), and the
    interpreter emits ``RuntimeWarning: coroutine '...from_config' was
    never awaited`` when the orphaned coroutine is garbage-collected. The
    parity guard
    (:func:`dataknobs_common.testing.assert_structured_config_consumer`)
    requires an async ``from_config`` override to delegate to
    ``from_config_async`` and a sync override to route through
    ``_coerce_config``.

    See :func:`dataknobs_common.testing.assert_structured_config_consumer`
    for the parity guard that pins these contracts at test time.
    """

    CONFIG_CLS: ClassVar[type[StructuredConfig]]

    def __init__(
        self,
        config: ConfigT | Mapping[str, Any] | None = None,
        *,
        _components: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(config, self.CONFIG_CLS):
            if kwargs:
                raise TypeError(
                    f"{type(self).__name__}: cannot mix typed "
                    f"`config={type(config).__name__}` with loose "
                    f"kwargs ({sorted(kwargs)})."
                )
            self._config: ConfigT = config
        elif config is not None and not isinstance(config, Mapping):
            raise TypeError(
                f"{type(self).__name__}: `config` must be "
                f"{self.CONFIG_CLS.__name__} or Mapping, got "
                f"{type(config).__name__}."
            )
        else:
            merged = self.CONFIG_CLS.merge_inputs(config or {}, kwargs)
            self._config = cast("ConfigT", self.CONFIG_CLS.from_dict(merged))
        # Continue the cooperative multiple-inheritance chain before
        # derived setup. For a single-base consumer (e.g. an event-bus
        # backend) ``super()`` is ``object`` and this is a no-op —
        # behaviour is identical to a plain consumer. For a
        # multiple-inheritance consumer
        # (data backends, vector stores) this runs the remaining
        # non-config bases' ``__init__``; under the unified construction
        # model those bases take no construction args (they expose
        # ``_setup``, not a competing config ctor). The mixin must be
        # listed FIRST among the bases so its ``__init__`` is the entry
        # point — :func:`assert_structured_config_consumer` pins this.
        super().__init__()
        # Injected collaborators (objects supplied by the orchestrating
        # parent, NOT config data). Empty for config-only construction —
        # every existing event-bus / data-backend consumer sees ``{}``.
        # ``_components`` is a keyword-only, underscore-prefixed internal
        # channel: it cannot collide with a config field and direct/loose
        # construction never sets it. See :meth:`from_config` /
        # :meth:`from_components` for the public entry points.
        self._components: dict[str, Any] = dict(_components or {})
        # True only when assembled from pre-built collaborators via
        # :meth:`from_components`; lets an async ``_ainit`` short-circuit
        # the config-driven collaborator build.
        self._prebuilt: bool = False
        self._setup()

    @property
    def config(self) -> ConfigT:
        """Typed read-only view of the construction parameters."""
        return self._config

    @property
    def components(self) -> Mapping[str, Any]:
        """Read-only view of injected collaborators.

        Empty (``{}``) for config-only construction. Populated when
        collaborators are passed through :meth:`from_config`,
        :meth:`from_config_async`, or :meth:`from_components` — objects
        supplied by the orchestrating parent (a shared knowledge base, a
        bot's main LLM, a prompt resolver, pre-built test doubles) that
        are *not* part of this object's own config. The sync
        :meth:`_setup` hook may read this; the async :meth:`_ainit` hook
        also receives the collaborators it declares as keyword arguments
        (signature-aware delivery — see :meth:`_ainit`).
        """
        return types.MappingProxyType(self._components)

    #: Names of injected collaborators THIS consumer requires to function.
    #: The read-side counterpart to :attr:`INTERNAL_COMPONENTS` (which
    #: declares what NOT to forward); this declares what MUST be present.
    #: Machine-readable for tooling / config-lint / a composing parent, and
    #: consumed by :meth:`missing_components` / :meth:`require_components`.
    #: Defaults to empty (zero behavior change for every existing consumer).
    #:
    #: Orthogonal to :attr:`INTERNAL_COMPONENTS` — the two sets may overlap
    #: or be disjoint. A collaborator can be **both** (consumed internally
    #: AND required — e.g. an FSM handle a composing strategy both keeps to
    #: itself and cannot run without), **expected-only** (a required
    #: collaborator this consumer forwards to children unchanged), or
    #: **internal-only** (a cache the consumer builds itself, required of no
    #: injector). Declare each set for its own concern rather than conflating
    #: them.
    #:
    #: No MRO auto-union: :meth:`expected_components` returns the
    #: most-derived class's own ``EXPECTED_COMPONENTS`` (matching how
    #: :meth:`forwardable_components` reads :attr:`INTERNAL_COMPONENTS` and
    #: the ``CapabilityMixin`` / ``SUPPORTED_CAPABILITIES`` convention). A
    #: subclass extending the set must union explicitly::
    #:
    #:     EXPECTED_COMPONENTS = Base.EXPECTED_COMPONENTS | {"extra_dep"}
    EXPECTED_COMPONENTS: ClassVar[frozenset[str]] = frozenset()

    #: Names of injected collaborators this consumer ACCEPTS and does not
    #: require. The *may* half of the advertise surface, where
    #: :attr:`EXPECTED_COMPONENTS` is the *must* half.
    #:
    #: **Why two fields rather than one.** A name belongs here when the
    #: consumer has a real injection point for it — ``from_components``
    #: takes it, and the object behaves differently when it arrives — *and*
    #: the object is complete without it, because it resolves one from its
    #: own config or does without. Declared under ``EXPECTED_COMPONENTS``
    #: instead, such a name makes a correctly built consumer report itself
    #: under-wired: :meth:`missing_components` names it and
    #: :meth:`require_components` raises, on an object with nothing wrong
    #: with it. That is not a hypothetical: it is the reading a consumer in
    #: ``dataknobs-data`` ran into, and this field is what it produced.
    #:
    #: **Read by :meth:`accepted_components` only.** It is deliberately
    #: absent from :meth:`missing_components`, :meth:`missing_from` and
    #: :meth:`require_components` — an optional collaborator can never be
    #: missing, and a field that fed those would be the first field again
    #: under a second name. A caller writing a ``from_components`` call wants
    #: :meth:`accepted_components`; a composing parent checking whether it can
    #: satisfy a child wants :meth:`expected_components`.
    #:
    #: Orthogonal to :attr:`INTERNAL_COMPONENTS` on the same terms
    #: ``EXPECTED_COMPONENTS`` is, and disjoint from ``EXPECTED_COMPONENTS``
    #: itself by construction: a name cannot be both required and not. No MRO
    #: auto-union, matching the sibling fields — a subclass extending the set
    #: unions explicitly.
    OPTIONAL_COMPONENTS: ClassVar[frozenset[str]] = frozenset()

    #: Names of injected collaborators THIS class consumes itself.
    #: Excluded from :meth:`forwardable_components` so children built
    #: by composing strategies do not inherit their parent's own
    #: collaborators (FSM handles, internal caches, etc.). Defaults to
    #: empty — only composing strategies need override.
    INTERNAL_COMPONENTS: ClassVar[frozenset[str]] = frozenset()

    def forwardable_components(self) -> dict[str, Any]:
        """Return collaborators safe to forward to child consumers.

        Returns ``self.components`` minus the names declared in
        :attr:`INTERNAL_COMPONENTS`. The fresh dict is suitable to
        spread into a child's construction call::

            class MyComposingStrategy(
                StructuredConfigConsumer[MyConfig], ReasoningStrategy,
            ):
                INTERNAL_COMPONENTS = frozenset(
                    {"my_internal_collaborator"}
                )

                def _build_child(self, child_section: Mapping[str, Any]):
                    # The registry reads the child's key from the
                    # section, so it must be a mapping. A typed child
                    # config goes with ``key=`` instead.
                    return get_registry().create(
                        config=child_section,
                        **self.forwardable_components(),
                    )

        The wizard reference adopter declares
        ``INTERNAL_COMPONENTS = frozenset({"wizard_fsm"})`` so per-stage
        sub-strategies do not receive the outer wizard's FSM handle;
        every other collaborator threaded through
        ``WizardReasoning.from_config(config, **components)`` flows
        through opaquely.
        """
        if not self.INTERNAL_COMPONENTS:
            return dict(self._components)
        return {k: v for k, v in self._components.items() if k not in self.INTERNAL_COMPONENTS}

    def set_component(self, name: str, value: Any, *, allow_overwrite: bool = True) -> None:
        """Inject or replace an injected collaborator after construction.

        Construction-time injection (:meth:`from_config`,
        :meth:`from_components`) covers collaborators that exist when the
        consumer is built. Some do not: a collaborator that itself depends
        on the fully-built consumer (a circular dependency), or a resource
        built later at application-lifespan / setup time. ``set_component``
        is the supported write path for those — it writes the private
        backing store behind the read-only :attr:`components` view.

        The value is immediately visible via :attr:`components` and included
        in :meth:`forwardable_components` (unless ``name`` is in
        :attr:`INTERNAL_COMPONENTS`, which is never forwarded to children —
        setting such a name affects only this consumer).

        **Read-once boundary.** Whether this write *reaches* a consuming
        subsystem depends on when that subsystem reads its collaborators. A
        consumer that re-reads :attr:`components` / :meth:`forwardable_components`
        afresh per operation (e.g. a per-turn rebuild) observes the update on
        its next read. A consumer that reads a collaborator **once** in
        :meth:`_setup` / :meth:`_ainit` / :meth:`_adopt_components` folds it
        into derived state at construction and does **not** re-consume it — for
        those, ``set_component`` must be called before that first read. Note
        this is impossible for a genuine circular dependency (the collaborator
        does not exist when ``_ainit`` runs); such a consumer must consume the
        collaborator lazily per-operation instead.

        **Threading.** The write is *not* synchronized. It mutates the plain
        ``dict`` that :attr:`components` / :meth:`forwardable_components` read,
        so it must occur on the same thread that reads those — inject before the
        consumer begins serving, or from the same event-loop thread. Calling
        ``set_component`` from a background thread while another thread iterates
        :meth:`forwardable_components` can raise ``RuntimeError: dictionary
        changed size during iteration``. Cross-thread injection is not supported.

        Args:
            name: Collaborator key (as it would appear in :attr:`components`).
            value: The collaborator object.
            allow_overwrite: When ``False``, raise ``ValueError`` if ``name``
                is already present (inject-only). Defaults to ``True``
                (inject-or-replace).

        Raises:
            ValueError: ``allow_overwrite=False`` and ``name`` already present.
        """
        if not allow_overwrite and name in self._components:
            raise ValueError(
                f"Component {name!r} already present on {type(self).__name__}; "
                "pass allow_overwrite=True to replace it."
            )
        self._components[name] = value

    def set_components(self, values: Mapping[str, Any], *, allow_overwrite: bool = True) -> None:
        """Inject or replace several injected collaborators at once.

        Bulk form of :meth:`set_component` — the shape a caller previously
        expressed as ``self._components.update(values)`` (reaching past the
        read-only view). The read-once boundary documented on
        :meth:`set_component` applies identically.

        With ``allow_overwrite=False`` the write is **all-or-nothing**: if
        *any* key in ``values`` is already present, a ``ValueError`` is raised
        and **no** entries are applied — a partial bulk write never leaves the
        consumer half-wired.

        Args:
            values: Collaborator key → object mapping.
            allow_overwrite: When ``False``, raise ``ValueError`` if any key in
                ``values`` is already present. Defaults to ``True``.

        Raises:
            ValueError: ``allow_overwrite=False`` and any key already present.
        """
        if not allow_overwrite:
            clashes = [name for name in values if name in self._components]
            if clashes:
                raise ValueError(
                    f"Component(s) {clashes!r} already present on "
                    f"{type(self).__name__}; pass allow_overwrite=True to "
                    "replace them."
                )
        self._components.update(values)

    @classmethod
    def expected_components(cls) -> frozenset[str]:
        """Return the collaborator names this consumer requires (advertise).

        The advertise query for :attr:`EXPECTED_COMPONENTS`. Class-level (no
        instance needed) so tooling, config-lint, or a composing parent can
        ask what a consumer requires *before* constructing it. Returns the
        most-derived class's own ``EXPECTED_COMPONENTS`` — no MRO auto-union
        (see :attr:`EXPECTED_COMPONENTS` for the explicit-union recipe).
        """
        return cls.EXPECTED_COMPONENTS

    @classmethod
    def optional_components(cls) -> frozenset[str]:
        """Return the collaborators this consumer accepts and does not require.

        The advertise query for :attr:`OPTIONAL_COMPONENTS`, on
        :meth:`expected_components`' terms — class-level, most-derived class's
        own set, no MRO auto-union. Feeds no diff: see the field for why an
        optional collaborator is never *missing*.
        """
        return cls.OPTIONAL_COMPONENTS

    @classmethod
    def accepted_components(cls) -> frozenset[str]:
        """Return every collaborator this consumer takes, required or not.

        The union of :meth:`expected_components` and
        :meth:`optional_components` — what a caller writing a
        ``from_components(...)`` call is asking for when it asks what this
        class accepts. The two halves stay separately readable because only
        one of them is a requirement, and conflating them is what makes a
        correctly built consumer report itself under-wired.
        """
        return cls.expected_components() | cls.optional_components()

    @classmethod
    def missing_from(cls, available: Iterable[str]) -> frozenset[str]:
        """Expected collaborators absent from a candidate set (class-level diff).

        The instance-free pure diff: ``expected_components() - available``. Use
        it to test a candidate collaborator set against the class *without
        constructing it* — e.g. a composing parent checking whether the
        collaborators it would forward satisfy a child's requirements before it
        builds the child. Pairs with the :meth:`expected_components` classmethod
        as the pre-construction half of the advertise surface.

        The instance :meth:`missing_components` delegates here, defaulting
        ``available`` to the consumer's own live components.
        """
        return cls.expected_components() - set(available)

    def missing_components(self, available: Iterable[str] | None = None) -> frozenset[str]:
        """Expected collaborators not currently present (pure diff, no raise).

        The composable building block behind :meth:`require_components`.
        ``available`` defaults to this consumer's own injected collaborators
        (:attr:`components` keys), so it reads live and reflects any
        :meth:`set_component` write. Pass an explicit ``available`` to test a
        candidate set against *this instance's* class. To run the same diff
        without an instance (the pre-construction case), call the
        :meth:`missing_from` classmethod directly.

        Returns the set of required-but-absent names rather than raising —
        this hands the warn-vs-raise policy to the caller (log a warning off
        the diff, or call :meth:`require_components` to raise).
        """
        present = self._components if available is None else available
        return type(self).missing_from(present)

    def require_components(self, available: Iterable[str] | None = None) -> None:
        """Raise ``ConfigurationError`` if any required collaborator is missing.

        The blessed loud check — the reference impl of "raise if under-wired",
        named for the ``require_capability`` convention (``require_*`` = "raise
        if not satisfied"). A missing required collaborator is a wiring /
        configuration error, so it raises :class:`ConfigurationError` naming the
        absent collaborator(s). ``available`` behaves as on
        :meth:`missing_components` (defaults to this consumer's own components).

        The check is **presence-of-key, not truthiness**: a collaborator
        injected as ``None`` (a sentinel, or a mis-wire that resolved to
        ``None``) counts as satisfied — it matches :meth:`set_component`'s
        presence semantics and avoids guessing what "empty" means for an
        arbitrary collaborator. This guards against an *un-injected*
        collaborator, not against a ``None``-valued one.

        **Opt-in — NEVER auto-called at construction.** The mixin does not
        invoke this from ``__init__`` / :meth:`from_config` /
        :meth:`from_components` / :meth:`_ainit`. Three shipped realities make
        an automatic construction-time check wrong:

        1. A required collaborator may be a **circular dependency** that depends
           on the fully-built consumer and thus does not exist at construction —
           it is injected afterward via :meth:`set_component`.
        2. :meth:`set_component` may satisfy an expected component *after*
           ``__init__`` returns.
        3. Only the consumer knows when its wiring is complete (the read-once
           boundary documented on :meth:`set_component`).

        Call it at *your* wiring boundary, after any :meth:`set_component`. For a
        circular-dependency expected component, call it *after* injecting the
        collaborator — never at construction (impossible then; consume such a
        collaborator lazily per-operation instead).
        """
        missing = self.missing_components(available)
        if missing:
            raise ConfigurationError(
                f"{type(self).__name__} is missing required component(s): "
                f"{sorted(missing)!r}. Inject them via from_config(...), "
                "from_components(...), or set_component(...) before use.",
                context={
                    "missing": sorted(missing),
                    "consumer": type(self).__name__,
                },
            )

    @classmethod
    def _coerce_config(cls, config: Mapping[str, Any] | StructuredConfig) -> ConfigT:
        """Coerce a dict-or-typed ``config`` argument to a typed ``ConfigT``.

        Shared by :meth:`from_config` and any subclass that overrides
        ``from_config`` to deliver the typed config through a non-default
        ctor slot (e.g. :class:`PostgresEventBus`, whose first positional
        is the legacy ``connection_string``). Centralizing the guard here
        means every ``from_config`` path rejects a config of the wrong
        ``StructuredConfig`` subclass with the same clear ``TypeError``
        rather than the opaque ``dict()``-on-dataclass crash that
        ``from_dict`` would otherwise raise.

        Raises:
            TypeError: When ``config`` is neither ``CONFIG_CLS`` nor a
                mapping -- a programming error, not an authoring one.
            ConfigFieldError: When a mapping does not fit ``CONFIG_CLS``;
                see :meth:`StructuredConfig.from_dict`.
        """
        if isinstance(config, cls.CONFIG_CLS):
            return cast("ConfigT", config)
        if not isinstance(config, Mapping):
            raise TypeError(
                f"{cls.__name__}.from_config: `config` must be "
                f"{cls.CONFIG_CLS.__name__} or Mapping, got "
                f"{type(config).__name__}."
            )
        return cast("ConfigT", cls.CONFIG_CLS.from_dict(config))

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | StructuredConfig,
        **components: Any,
    ) -> Self:
        """Build an instance from a config dict or typed config.

        The recommended programmatic-construction entry point. Registry
        factories collapse to one-line wrappers over this. A typed
        ``config`` of the wrong ``StructuredConfig`` subclass (not
        ``CONFIG_CLS``) raises ``TypeError``.

        Injected collaborators (objects supplied by the orchestrating
        parent — a shared knowledge base, a prompt resolver, a bot's main
        LLM) are passed as keyword ``components``. They are stored on
        ``self._components`` (see :attr:`components`) and made available
        to :meth:`_setup`; they are *not* folded into ``self.config``.
        The collaborator-free call ``from_config(config)`` is unchanged.

        Raises:
            TypeError: As :meth:`_coerce_config`, for a config of the wrong type.
            ConfigFieldError: As :meth:`_coerce_config`, for a mapping that
                does not fit ``CONFIG_CLS``.
        """
        return cls(cls._coerce_config(config), _components=components or None)

    @classmethod
    async def from_config_async(
        cls,
        config: Mapping[str, Any] | StructuredConfig,
        **components: Any,
    ) -> Self:
        """Async construction: sync assemble, then ``await _ainit()``.

        The canonical way to build a consumer whose initialization is
        asynchronous — databases/vector stores that connect eagerly,
        LLM-backed bots, knowledge-base warmup. Synchronous consumers
        ignore this and use :meth:`from_config`. Accepts dict or typed
        config through the same :meth:`_coerce_config` guard
        ``from_config`` uses, so a wrong-subclass typed config raises the
        same clear ``TypeError``.

        Injected collaborators are passed as keyword ``components`` and
        delivered to :meth:`_ainit` as keyword arguments (in addition to
        being stored on ``self._components``). The collaborator-free call
        ``from_config_async(config)`` delivers nothing to ``_ainit`` and
        is unchanged.

        A subclass whose async factory consumes the typed config through
        a non-default ctor slot may override this; the override must
        still route through :meth:`_coerce_config` (pinned by
        :func:`dataknobs_common.testing.assert_structured_config_consumer`).

        Raises:
            TypeError: As :meth:`from_config`.
            ConfigFieldError: As :meth:`from_config`.
        """
        obj = cls(cls._coerce_config(config), _components=components or None)
        await obj._ainit(**_components_for_hook(cls._ainit, obj._components))
        return obj

    @classmethod
    def from_components(
        cls,
        config: ConfigT | Mapping[str, Any] | None = None,
        **collaborators: Any,
    ) -> Self:
        """Assemble from pre-built collaborators, skipping config-driven build.

        The companion to :meth:`from_config` for the dual-input shape
        where a parent already holds fully-built collaborators (a
        pre-built vector store, an LLM provider, child sub-objects) and
        wants to inject them directly rather than have the consumer build
        them from config. Recurs across the object graph: an orchestrator
        builds children, then hands them to the parent.

        ``config`` is an optional snapshot of the scalar knobs; when
        omitted it defaults to ``CONFIG_CLS()`` (valid only when every
        config field has a default — pass a ``config`` for configs with
        required fields). The collaborators are stored on
        ``self._components``, ``self._prebuilt`` is set ``True``, and
        :meth:`_adopt_components` is called so the subclass binds its
        collaborator attributes. A consumer's :meth:`_ainit` should
        short-circuit when ``self._prebuilt`` is ``True`` so a later
        :meth:`from_config_async` does not rebuild what is already wired.

        Raises:
            ConfigFieldError: When ``config`` is omitted and ``CONFIG_CLS``
                has required fields, naming them; or as :meth:`from_config`
                for a mapping that does not fit.
        """
        if config is not None:
            cfg: ConfigT = cls._coerce_config(config)
        else:
            # Asked of the class rather than read off a constructor
            # ``TypeError``, which would also catch one raised by a
            # ``__post_init__`` for a reason that has nothing to do with this.
            missing = list(_required_fields(cls.CONFIG_CLS))  # type: ignore[arg-type]  # see _redacted_repr
            if missing:
                raise _missing_fields_error(
                    cls.CONFIG_CLS,
                    missing,
                    preamble=(
                        f"{cls.__name__}.from_components: CONFIG_CLS "
                        f"{cls.CONFIG_CLS.__name__} cannot be default-constructed; "
                        "pass a `config=` snapshot covering its required fields. "
                    ),
                )
            cfg = cast("ConfigT", cls.CONFIG_CLS())
        obj = cls(cfg, _components=collaborators or None)
        obj._prebuilt = True
        obj._adopt_components(**_components_for_hook(cls._adopt_components, obj._components))
        return obj

    def _setup(self) -> None:
        """Subclass hook: derived-attribute computation after ``self._config``.

        Default no-op. Override to initialize derived attributes
        computed from ``self.config.*`` (connection-pool placeholders,
        lock/handle initialization, etc.). Field normalization belongs
        in the config dataclass (``_normalize_dict`` / ``__post_init__``),
        not here — ``_setup`` runs after ``self._config`` is frozen.
        Called once during ``__init__`` (both sync and async paths).

        Injected collaborators (if any) are already on ``self.components``
        when ``_setup`` runs, so a sync consumer can bind them here. Note
        that ``self._prebuilt`` is always ``False`` in ``_setup`` — it is
        set after ``__init__`` returns, so the ``_prebuilt`` short-circuit
        is only observable in :meth:`_ainit` / :meth:`_adopt_components`,
        not here.
        """

    async def _ainit(self, **components: Any) -> None:
        """Subclass hook: async initialization after sync construction.

        Default no-op. Override for connection establishment, provider
        warmup, KB ingest, async collaborator construction, or any
        awaitable setup that cannot run in the synchronous
        :meth:`_setup`. Runs exactly once, after ``_setup``, when the
        object is built via :meth:`from_config_async`. Objects built via
        the synchronous path (``__init__`` / :meth:`from_config`) do NOT
        run ``_ainit`` automatically — async setup is opt-in via the
        async entry point.

        Injected collaborators passed to :meth:`from_config_async` are
        delivered here as keyword arguments (the same objects are always
        on ``self._components`` regardless). Delivery is signature-aware:
        a hook declaring ``**kwargs`` receives every collaborator; one
        declaring named params receives only the matching subset; a no-arg
        override receives none (and reads ``self.components`` instead). An
        override that consumes a collaborator should declare it
        keyword-only with a default — e.g.
        ``async def _ainit(self, *, knowledge_base=None, **_: Any)`` — so the
        zero-injection call is safe; an undeclared collaborator is dropped
        from delivery rather than crashing the hook. Close the parameter
        list with ``**_: Any``. Delivery tolerates a narrowed signature,
        but this method's *declared* one is ``**components``, so a type
        checker reads the narrowing as an override that refuses keywords
        the base accepts — a finding about the declaration, on a hook
        whose narrowing is the documented way to use it. A collaborator param
        *without* a default (or a required positional) still breaks the
        zero-injection path and is rejected by
        :func:`dataknobs_common.testing.assert_structured_config_consumer`.
        A consumer that also supports :meth:`from_components` should
        ``return`` early when ``self._prebuilt`` is ``True``.
        """

    def _adopt_components(self, **collaborators: Any) -> None:
        """Subclass hook: bind pre-built collaborators from :meth:`from_components`.

        Default no-op. Override to assign the collaborator attributes a
        config-driven :meth:`_ainit` would otherwise build (e.g.
        ``self._vector_store = vector_store``). Called once, synchronously,
        immediately after construction when the object is assembled via
        :meth:`from_components`. Delivery is signature-aware exactly as for
        :meth:`_ainit`: ``**kwargs`` receives every collaborator, named
        params receive the matching subset, a no-arg override receives
        none (collaborators stay on ``self.components``). Consumed
        parameters should be keyword-only with defaults so the
        zero-injection path is safe; a param without a default is rejected
        by :func:`dataknobs_common.testing.assert_structured_config_consumer`.
        """


__all__ = [
    "SKIP_VALIDATION",
    "ConfigClassResolution",
    "ConfigClassResolver",
    "ConfigT",
    "StructuredConfig",
    "StructuredConfigConsumer",
    "config_registries",
    "fingerprint_value",
    "register_sensitive_interior_key",
    "unknown_keys_error",
]
