"""The ``_UNKNOWN_KEYS`` policy on :class:`StructuredConfig`.

``from_dict`` projects a dict onto the declared fields and drops the rest.
That is right for a config travelling with the routing key that selected it,
and wrong wherever every field has a working default: there, a misspelled key
does not fail, it succeeds against the wrong thing. The policy lets a class
say which of the two it is.

The default stays ``"ignore"`` deliberately. Flipping it for every
``StructuredConfig`` subclass at once is a separate decision from giving one
family the ability to opt in, and these tests pin the default so that
decision has to be taken rather than arrived at.
"""

from __future__ import annotations

import difflib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import pytest

from dataknobs_common.structured_config import StructuredConfig


@dataclass(frozen=True)
class LenientConfig(StructuredConfig):
    """Default policy: an unmatched key is discarded."""

    host: str = "localhost"


@dataclass(frozen=True)
class StrictConfig(StructuredConfig):
    """Opted in: an unmatched key is a ``ValueError``."""

    host: str = "localhost"
    connection_string: str = ""

    _UNKNOWN_KEYS: ClassVar[Literal["ignore", "raise"]] = "raise"


@dataclass(frozen=True)
class StrictWithAlias(StrictConfig):
    """Declares an input spelling its normalizer consumes."""

    port: int = 5432

    _INPUT_KEYS: ClassVar[frozenset[str]] = frozenset({"hostname"})

    @classmethod
    def _normalize_dict(cls, raw: dict[str, str]) -> dict[str, str]:
        if "hostname" in raw:
            raw.setdefault("host", raw.pop("hostname"))
        return raw


@dataclass(frozen=True)
class StrictWithMoreAliases(StrictWithAlias):
    """Adds one alias; must keep its base's."""

    _INPUT_KEYS: ClassVar[frozenset[str]] = frozenset({"portnum"})

    @classmethod
    def _normalize_dict(cls, raw: dict[str, str]) -> dict[str, str]:
        if "portnum" in raw:
            raw.setdefault("port", raw.pop("portnum"))
        return super()._normalize_dict(raw)


class TestTheDefaultIsUnchanged:
    def test_an_unmatched_key_is_still_discarded(self) -> None:
        cfg = LenientConfig.from_dict({"host": "h", "hosst": "typo"})
        assert cfg.host == "h"

    def test_the_class_reports_the_default_policy(self) -> None:
        assert LenientConfig._UNKNOWN_KEYS == "ignore"
        assert StructuredConfig._UNKNOWN_KEYS == "ignore"


class TestOptingIn:
    def test_an_unmatched_key_raises(self) -> None:
        with pytest.raises(ValueError, match="hosst"):
            StrictConfig.from_dict({"hosst": "typo"})

    def test_the_error_suggests_the_near_miss(self) -> None:
        with pytest.raises(ValueError, match="did you mean 'host'"):
            StrictConfig.from_dict({"hosst": "typo"})

    def test_the_error_suggests_a_longer_key_the_input_prefixes(self) -> None:
        """``conn`` scores too low for difflib but prefixes the real key."""
        with pytest.raises(ValueError, match="did you mean 'connection_string'"):
            StrictConfig.from_dict({"conn": "postgres://..."})

    @pytest.mark.parametrize(
        ("spelling", "difflib_finds_it"),
        [("connection", True), ("conn", False), ("hosst", True)],
    )
    def test_which_branch_supplies_each_suggestion(
        self, spelling: str, difflib_finds_it: bool
    ) -> None:
        """Pin the branch, not only the message, so the fallback's example stays true.

        The two branches give the same message, so asserting the message alone
        cannot tell which one ran. ``connection`` scores 0.74 against
        ``connection_string`` and difflib answers it; only a spelling as short
        as ``conn`` (0.38) reaches the prefix fallback.
        """
        accepted = sorted(("connection_string", "host"))
        assert bool(difflib.get_close_matches(spelling, accepted, n=1, cutoff=0.6)) is (
            difflib_finds_it
        )
        with pytest.raises(ValueError, match="did you mean"):
            StrictConfig.from_dict({spelling: "x"})

    def test_the_error_lists_the_accepted_keys(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            StrictConfig.from_dict({"wildly_unrelated": 1})
        message = str(excinfo.value)
        assert "Accepted keys: connection_string, host." in message
        assert "did you mean" not in message, "no near miss should be invented"

    def test_every_unmatched_key_is_named_at_once(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            StrictConfig.from_dict({"aaa": 1, "zzz": 2})
        message = str(excinfo.value)
        assert "'aaa'" in message and "'zzz'" in message

    def test_a_matching_config_still_builds(self) -> None:
        assert StrictConfig.from_dict({"host": "h"}).host == "h"


class TestRoutingKeys:
    """The object-graph layer's vocabulary is tolerated, not advertised."""

    @pytest.mark.parametrize("key", ["backend", "class", "factory", "name", "type"])
    def test_a_routing_key_passes_through(self, key: str) -> None:
        cfg = StrictConfig.from_dict({key: "whatever", "host": "h"})
        assert cfg.host == "h"

    def test_a_routing_key_is_not_offered_as_an_answer(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            StrictConfig.from_dict({"wildly_unrelated": 1})
        assert "backend" not in str(excinfo.value)

    def test_the_class_directive_passes_through_like_its_alternative(self) -> None:
        """``class`` and ``factory`` are alternatives inside one condition.

        The object-graph layer chooses between them in a single branch --
        ``if "class" in config or "factory" in config`` -- and pops whichever
        it finds before ``from_dict`` is reached. A resource list writes
        ``- name: primary`` / ``class: pkg.mod.Thing`` / ``host: ...`` as one
        mapping exactly as it writes the ``factory`` form, so tolerating one
        alternative and raising on the other splits a single vocabulary in
        half. Nine documented samples use the spelling that raised.
        """
        cfg = StrictConfig.from_dict({"class": "pkg.mod.Thing", "host": "h"})
        assert cfg.host == "h"


class TestInputKeys:
    def test_a_declared_alias_is_accepted(self) -> None:
        assert StrictWithAlias.from_dict({"hostname": "h"}).host == "h"

    def test_an_undeclared_neighbour_of_it_is_not(self) -> None:
        with pytest.raises(ValueError, match="hostnam"):
            StrictWithAlias.from_dict({"hostnam": "h"})

    def test_aliases_union_across_the_mro(self) -> None:
        """A subclass declares only what it adds."""
        cfg = StrictWithMoreAliases.from_dict({"hostname": "h", "portnum": 6000})
        assert (cfg.host, cfg.port) == ("h", 6000)

    def test_the_error_lists_inherited_aliases_too(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            StrictWithMoreAliases.from_dict({"wildly_unrelated": 1})
        message = str(excinfo.value)
        assert "hostname" in message and "portnum" in message


class TestAccepts:
    def test_it_reports_fields(self) -> None:
        assert StrictConfig.accepts("host") is True

    def test_it_reports_declared_aliases(self) -> None:
        assert StrictWithAlias.accepts("hostname") is True

    def test_it_reports_inherited_aliases(self) -> None:
        assert StrictWithMoreAliases.accepts("hostname") is True

    def test_it_rejects_an_unknown_key(self) -> None:
        assert StrictConfig.accepts("hosst") is False

    def test_it_excludes_routing_keys(self) -> None:
        """Tolerated by ``from_dict``, but not part of this config's surface."""
        assert StrictConfig.accepts("backend") is False

    def test_it_answers_for_a_lenient_class_too(self) -> None:
        """The question is about the surface, not about the policy."""
        assert LenientConfig.accepts("host") is True
        assert LenientConfig.accepts("hosst") is False


class TestTheDeclarationItselfIsValidated:
    """A misdeclared policy must fail at class definition, not quietly.

    Both attributes are consumed without any check on their shape:
    ``_UNKNOWN_KEYS`` through a bare ``== "raise"``, ``_INPUT_KEYS`` through
    a ``frozenset`` union. So a wrong value does not fail -- it reverts to
    the lenient default while the source reads as opted in, which is the
    exact failure this module exists to prevent, reappearing one level up in
    the declaration.

    Runtime validation rather than typing alone, for the same reason
    ``_MAX_REDACT_DEPTH`` is validated here despite being annotated
    ``ClassVar[int]``: the subclasses that matter are consumers', and a
    library cannot assume its consumers run a type checker.
    """

    def test_a_policy_value_that_is_not_a_policy_is_refused(self) -> None:
        """``"Raise"`` compares unequal to ``"raise"`` and so means ``"ignore"``."""
        with pytest.raises(ValueError, match="_UNKNOWN_KEYS"):

            @dataclass(frozen=True)
            class WrongCase(StructuredConfig):
                host: str = "localhost"

                # Annotated loosely on purpose, so the wrong *value* is
                # the subject. No annotation makes this silent under mypy --
                # widening the base's Literal is an incompatible override,
                # and keeping the Literal rejects the value directly. That
                # is the point: the runtime guard is what catches a project
                # not running mypy, and it catches it at class creation.
                _UNKNOWN_KEYS: ClassVar[str] = "Raise"  # type: ignore[assignment]

    def test_a_non_string_policy_value_is_refused(self) -> None:
        with pytest.raises(ValueError, match="_UNKNOWN_KEYS"):

            @dataclass(frozen=True)
            class Booleaned(StructuredConfig):
                host: str = "localhost"

                _UNKNOWN_KEYS: ClassVar[Any] = True

    def test_the_two_real_policy_values_are_accepted(self) -> None:
        """The check must not fire on either legitimate declaration."""

        @dataclass(frozen=True)
        class Raising(StructuredConfig):
            host: str = "localhost"

            _UNKNOWN_KEYS: ClassVar[Literal["ignore", "raise"]] = "raise"

        @dataclass(frozen=True)
        class Ignoring(StructuredConfig):
            host: str = "localhost"

            _UNKNOWN_KEYS: ClassVar[Literal["ignore", "raise"]] = "ignore"

        assert Raising.accepts("host") and Ignoring.accepts("host")

    def test_a_bare_string_alias_set_is_refused(self) -> None:
        """A ``str`` is iterable, so the union would explode it into characters.

        ``_INPUT_KEYS = "connection_string"`` accepts ``'c'``, ``'o'``, ``'n'``
        ... and still rejects ``connection_string`` -- the declaration fails
        in both directions at once, and silently.
        """
        with pytest.raises(ValueError, match="_INPUT_KEYS"):

            @dataclass(frozen=True)
            class BareString(StructuredConfig):
                host: str = "localhost"

                _UNKNOWN_KEYS: ClassVar[Literal["ignore", "raise"]] = "raise"
                _INPUT_KEYS: ClassVar[Any] = "connection_string"

    def test_an_iterable_alias_set_is_accepted(self) -> None:
        """Any iterable of names is fine; only ``str`` is the trap."""

        @dataclass(frozen=True)
        class TupleDeclared(StructuredConfig):
            host: str = "localhost"

            _INPUT_KEYS: ClassVar[Any] = ("hostname", "host_name")

        assert TupleDeclared.accepts("hostname")

    def test_a_policy_declared_without_classvar_is_refused(self) -> None:
        """Without ``ClassVar`` the dataclass decorator makes it a *field*.

        It would then appear in ``dataclasses.fields()``, in ``to_dict()``,
        and -- the reason this is more than cosmetic -- in the accepted-key
        list of every error message the policy itself produces.
        """
        with pytest.raises(ValueError, match="ClassVar"):

            @dataclass(frozen=True)
            class Fielded(StructuredConfig):
                host: str = "localhost"

                # Missing ClassVar is the whole point of this case.
                _UNKNOWN_KEYS: Literal["ignore", "raise"] = "raise"  # type: ignore[misc]


@dataclass(frozen=True)
class StrictWithHints(StrictConfig):
    """Names the spellings other libraries use for its fields."""

    port: int = 5432

    _KEY_HINTS: ClassVar[Mapping[str, str]] = {"base_url": "host"}


@dataclass(frozen=True)
class StrictWithMoreHints(StrictWithHints):
    """Adds one hint; must keep its base's."""

    _KEY_HINTS: ClassVar[Mapping[str, str]] = {"socket": "port"}


class TestAKnownForeignSpellingIsAnswered:
    """``_KEY_HINTS``: a spelling too unlike the field for a near-miss search."""

    def test_the_hint_is_offered_where_no_near_miss_exists(self) -> None:
        assert not difflib.get_close_matches("base_url", ["connection_string", "host", "port"])
        with pytest.raises(ValueError, match=r"'base_url' \(did you mean 'host'\?\)"):
            StrictWithHints.from_dict({"base_url": "x"})

    def test_the_spelling_stays_refused_and_unlisted(self) -> None:
        assert not StrictWithHints.accepts("base_url")
        with pytest.raises(ValueError) as excinfo:
            StrictWithHints.from_dict({"base_url": "x"})
        assert "Accepted keys: connection_string, host, port." in str(excinfo.value)

    def test_a_subclass_adds_to_its_bases_hints(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            StrictWithMoreHints.from_dict({"base_url": "x", "socket": 1})
        message = str(excinfo.value)
        assert "'base_url' (did you mean 'host'?)" in message
        assert "'socket' (did you mean 'port'?)" in message

    def test_a_hint_naming_no_accepted_key_is_not_offered(self) -> None:
        """Pointing at a key the class also refuses would send the caller in a circle."""

        @dataclass(frozen=True)
        class Stale(StrictConfig):
            _KEY_HINTS: ClassVar[Mapping[str, str]] = {"base_url": "removed_field"}

        with pytest.raises(ValueError) as excinfo:
            Stale.from_dict({"base_url": "x"})
        assert "removed_field" not in str(excinfo.value)

    def test_a_hint_table_that_is_not_a_mapping_is_refused(self) -> None:
        with pytest.raises(ValueError, match="_KEY_HINTS"):

            @dataclass(frozen=True)
            class NotAMapping(StructuredConfig):
                host: str = "localhost"

                _KEY_HINTS: ClassVar[Any] = ("base_url", "host")


class TestTheSuggestionIsUseful:
    """The error names a likely intended spelling; it must not invent one."""

    def test_a_truncated_spelling_is_matched_by_prefix(self) -> None:
        """``connection`` scores below any difflib cutoff against its field."""
        with pytest.raises(ValueError, match="connection_string"):
            StrictConfig.from_dict({"connection": "postgresql://"})

    def test_an_empty_key_is_not_given_a_suggestion(self) -> None:
        """Every candidate starts with ``""``, so the prefix fallback matches all.

        The first accepted key alphabetically would otherwise be offered as
        the answer to a key that is not a misspelling of anything.
        """
        with pytest.raises(ValueError) as excinfo:
            StrictConfig.from_dict({"": 1})
        assert "did you mean" not in str(excinfo.value)


class TestANonStringKey:
    """A key that is not a string is refused by name, not by ``sorted``.

    YAML 1.1 reads an unquoted ``yes:`` or ``on:`` as ``True`` and ``null:``
    as ``None``, so a closed class meets such a key from any document. The
    check used to sort and fuzzy-match the keys, and both fail on a mixed or
    non-string key with a ``TypeError`` in their own words.
    """

    @pytest.mark.parametrize(
        "document",
        [{"host": "h", 1: "x"}, {1: "x"}, {True: "x"}, {None: "x"}],
        ids=["mixed", "int-alone", "bool", "null"],
    )
    def test_it_is_refused_as_a_config_field_error(self, document: dict[Any, Any]) -> None:
        from dataknobs_common.exceptions import ConfigFieldError

        with pytest.raises(ConfigFieldError, match="not a string") as excinfo:
            StrictConfig.from_dict(document)
        (key,) = (k for k in document if not isinstance(k, str))
        assert excinfo.value.context["non_string_keys"] == [repr(key)]

    def test_the_lenient_default_still_drops_it(self) -> None:
        assert LenientConfig.from_dict({"host": "h", 1: "x"}).host == "h"
