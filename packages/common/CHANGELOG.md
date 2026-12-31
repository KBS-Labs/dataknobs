# Changelog

All notable changes to the dataknobs-common package will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Fixed

- **The Elasticsearch fixtures keep working after a `pytester` test.** pytester
  restores `sys.modules` when its test ends, so a test using it that was the
  first in its worker to call one of the plugin's helpers dropped the
  `requests` they import lazily, and the next request failed with "You can only
  merge into CookieJar". The plugin now loads `requests` in `pytest_configure`,
  before any test runs. Importing `dataknobs_common` outside pytest still does
  not import it.
- **`SyncLoopBridge.close()` no longer cuts short a coroutine that a timed-out
  `run()` already cancelled.** Teardown cancels whatever is still on the loop
  and waits for it to unwind, and it cancelled a task that was already
  unwinding a second time: the second `CancelledError` landed inside the
  task's `finally` at its next await, abandoning the rollback or release it
  was part way through. It happened when `close()` followed a timeout closely
  enough for the loop to stop mid-unwind. A task already being cancelled is
  now waited for, not cancelled again.
- **`requires_elasticsearch` no longer skips a suite because another session
  is creating an index.** The readiness probe treated a single red
  `shards_availability` reading as a refusal, but every cluster reads red for
  the moment between accepting an index and placing its primary. With several
  suites against one cluster, a suite starting while another created an index
  skipped every Elasticsearch test it had. A red reading is now waited out with
  `_cluster/health?wait_for_status=yellow&timeout=5s`, and only a red that lasts
  the wait reads as unavailable; the pre-8.7 fallback's red cluster status is
  treated the same way. A healthy cluster makes no extra request.
- **`make_elasticsearch_test_index` logs an index deletion Elasticsearch
  refused**, at WARNING; it went unreported.
- **A registry bounds its own error once a factory has added words to it.**
  An error a `PluginRegistry` raised -- a nested lookup that missed, a nested
  factory's bounded failure -- passes through an outer factory as itself,
  because the registry wrote its text. A factory that caught one, appended the
  connection URL it tried and re-raised the same instance got that URL past
  `create`, `create_async`, `get` and `get_async`, since the registry
  recognised its error by a mark on the instance rather than by its words. It
  now passes one through only while its message and `context` are what the
  registry wrote, and while it carries no note added since; an amended one
  is bounded like any factory error, `"Failed to create plugin '<outer key>'
  (<type>)"`, with the amended error on `__cause__`. An error a dataknobs
  component names with an origin from the config it was given -- a grounded
  source, an ontology binding -- still passes through, origin included; an
  origin added with the public `naming_refusals` is the caller's text and is
  not. The same
  record now covers notes everywhere the written-by mark is read: an error
  given a note after it was marked (`add_note`) is no longer shown as
  dataknobs' words, since a note prints with it in every traceback and log
  line.

- **A backend declared unavailable is reported with its reason through the
  helpers.** `create_surfacing` called its `unknown` hook for every miss, so a
  helper turned `"Plugin 'vector' is not available here: needs the 'faiss'
  extra"` into `"Unknown memory type: vector"`, and the reader went looking
  for a typo in a name spelled correctly. The registry's own text now reaches
  the caller, as a `PluginUnavailableError`, and `unknown` is called only for
  a key the registry has never heard of. The miss's `context` carries the
  reason as `unavailable`.

- **Registering a plugin clears the unavailable marks of its aliases.**
  `declare_unavailable(key, aliases=...)` marks every spelling, and
  `register(key, ...)` cleared only the canonical key's mark, so an alias went
  on refusing, "not available here", a plugin that was registered.
  `register` now drops every mark that answers through the key, as
  `unregister` already did; the alias becomes an ordinary unknown key.

- **A factory's own words stay bounded past the doors that write around a
  registry.** `tokenizer_from_config` and `rules_from_config` caught a
  registry's bounded failure and interpolated the factory's error from
  `__cause__` into their own `ValidationError`, so a consumer tokenizer or
  variant-rule factory refusing with a connection URL put it in front of a
  document's author. The ontology loader's rung builder read back any
  `ValidationError` a rung factory raised, with the same effect for a consumer
  rung. Each now repeats a factory's words only when dataknobs wrote them and
  names anything else by its type — `tokenizer 'x' could not be built
  (ValidationError)`, `Failed to create plugin '<kind>' (ValidationError)` —
  with the original on `__cause__`. Every refusal a built-in tokenizer,
  variant rule or rung writes still reaches the author word for word: a
  parameter typo such as `{name: words, apostrophe: keep}` reads exactly as
  before. The two `*_from_config` functions raise `ValidationError` for every
  way a name cannot be built: a factory's own `NotFoundError` included, and a
  name declared with `declare_unavailable`, which is refused as `tokenizer 'x'
  is not available here: <reason>` rather than as unknown. A factory returning
  something not callable is named by its type
  rather than its `repr`, and so is a value in one of these refusals that a
  configuration document could not have written: a live object handed to
  `tokenizer_from_config`, `rules_from_config`, a rung's count, threshold or
  callable parameter, or a dotted path that resolves to an instance where
  `resolve_class` wanted a class.

- **`token_spans` keeps a combining mark in the word it is written on.** It
  decided a token character by `str.isalnum`, which is False for every
  combining mark, so `दुनिया` was three tokens with its vowel signs in none,
  and a decomposed `é` split its word. A token is now a run of alphanumerics
  and the combining marks (Unicode category `M*`) written on them: a mark
  continues a token and never starts one, so the U+FE0F that follows most
  emoji stays a boundary (`✈️Paris` holds the token `Paris`). The new
  `in_token(text, index)` says it for one position, and the edge rule
  (`punctuation_edges`, `edge_extensions`) and `narrowest` ask it, so a mark
  on a word is no longer punctuation a window is widened over or trimmed off.
  The scanning rungs inherit it: a declared name written with marks is one
  window, where `LexicalSignal` used to report it short by its last vowel
  sign. Two consequences: `default_normalizer` no longer changes any form's
  token count, so a vocabulary declaring a mark that case-folds to a letter
  (`U+0345`) keeps its `longest_form_tokens` bound; and a
  `longest_form_tokens` or `form_edge` declared by hand on a live binding,
  counted under the old rule, is still a valid upper bound — tokens only
  merge and edges only shrink — though a looser one for scripts with marks.
  A zero-width joiner (U+200C, U+200D) inside a word still splits it.

- **`PluginRegistry` keeps a factory's text out of every error it raises.**
  `get`, `get_async`, `create` and `create_async` bounded what a factory
  raised to `"Failed to create plugin '<key>' (<type>)"`, except a
  `NotFoundError` or `OperationError`, or any subclass of either, which passed
  through with the factory's message and `context`. A factory raising
  `OperationError(f"connection refused: {dsn}")` put the connection URL in
  the message a caller sees. Now:
  - a factory's `NotFoundError`, or a subclass, becomes a bounded
    `NotFoundError`;
  - anything else, `OperationError` and its subclasses included, becomes a
    bounded `OperationError`;
  - the original is on `__cause__`;
  - a `NotFoundError` or `OperationError` a registry raised, such as a
    nested registry's miss inside a composite factory, still passes through
    as itself;
  - a `ConfigFieldError` that `StructuredConfig` wrote (a missing field, an
    unknown or misspelt key, a key that is not a string), or an error other
    than a `NotFoundError` that a factory raised `from` one, becomes a
    `PluginConfigError` that keeps the refusal's words:
    `"Failed to create plugin '<key>': <refusal>"`, with the refusal's
    `context` plus `key` and `registry`. It is both a `ConfigFieldError` and
    an `OperationError`. The registry recognises the refusal by a mark only
    `StructuredConfig` sets, so a factory's own `ConfigFieldError` is bounded
    like any other error. The mark records the refusal's words as written,
    and those are what is carried: a factory that amends the refusal before
    raising it, with `naming_refusals` or by hand, adds nothing of its own.
    Only an error dataknobs wrote and marked as its own, raised `from` the
    refusal and unchanged since, is carried in its place, its `context`
    merged over the refusal's; that is how a grounded `database` source's
    `"Source '<name>': <refusal>"` reaches the caller of
    `create_source_from_config` with the source named.

  `except NotFoundError` and `except OperationError` catch what they caught
  before. **A caller catching a narrower class raised inside a factory**, for
  example a data backend's `DatabaseOperationError` from `registry.create`,
  finds it on `__cause__` instead.

- **`sanitize_for_json` writes a NaN or infinite float as `None`.** It passed
  them through, and `json.dumps` wrote them as `NaN` / `Infinity`, which is
  not JSON: `JSON.parse` and a Postgres `jsonb` column refuse the document.
  They are now written as `null`, as `JSON.stringify` writes them, so the
  key that holds one, the rest of its record and every position in its list
  are kept: `[1.0, nan, 3.0]` gives `[1.0, None, 3.0]`. It is a conversion,
  like an `Enum`'s, so it is not reported in any `on_drop` mode and
  `validate_json_safe` does not list it. It is lossy: a caller that stored
  such a value through Python's own `json`, which reads `NaN` back, now reads
  `None`, the same as for an infinity or a `None`. A dict entry whose key is a
  NaN or infinite float is dropped and reported (`x.nan (non-finite float key
  nan)`): `json.dumps` refuses that key under `allow_nan=False`, and two NaN
  keys are two entries it would write as one.

- **A value that holds itself no longer crashes `sanitize_for_json` or
  `validate_json_safe`.** A dict, list or dataclass that contained itself
  raised `RecursionError` in every `on_drop` mode. It is now dropped where it
  repeats and reported as a `cycle` (`items[1] (cycle)`), like any other drop;
  a value reached twice by different routes is not a cycle and is kept.

- **`sanitize_for_json` refuses an unknown `on_drop`.** Any value other than
  `"warn"` or `"error"` was treated as `"silent"`, so a misspelt `"error"`
  dropped data without saying so. Anything but the three modes now raises
  `ValueError`, and the parameter is typed `OnDrop`
  (`Literal["silent", "warn", "error"]`). A caller that passes a variable
  typed `str` now needs it typed `OnDrop` to pass mypy.

- **`sanitize_for_json` returns `None` for a value it drops at the top
  level.** A dropped value is left out of the container holding it, but a
  top-level value has none, and the function returned its private marker
  object instead: not JSON, so `json.dumps` of the result raised `TypeError`.
  This reached a bare `object()`, a `bytes` value, an `Enum` whose value has
  no rule, and an object whose `to_dict()` raises or returns something other
  than a dict, under `on_drop="silent"` (the default) and `"warn"`.
  `on_drop="error"` still raises.

- **`sanitize_for_json` writes a set, a date or time, a `Decimal`, a `UUID`
  and a path instead of dropping them.** The docs said sets and `datetime`
  values were handled, and they were dropped. A set or frozenset is now a
  list of its members, sorted by each member's JSON, as `as_data` writes one;
  a `datetime`, `date` or `time` is its `isoformat()`; a `Decimal` is its
  `str()` (a NaN or infinite one is `None`); a `UUID` and a path are their
  `str()`. These are conversions, so `validate_json_safe` and
  `sanitize_and_report` no longer list them. Each reads back as a `str`
  rather than its type. A caller that relied on such a value being left out
  now receives it. `bytes` and `timedelta` still have no rule and are
  dropped. A dropped set member is reported at `tags{}`.

- **`sanitize_for_json` and `validate_json_safe` read dict keys too.** A key
  `json.dumps` cannot write, such as a tuple, passed through both unchanged,
  so `json.dumps` of a "sanitized" result raised `TypeError` and
  `validate_json_safe` called it safe. An `Enum` key now becomes its value,
  as an `Enum` value does. An entry with any other key is dropped by
  `sanitize_for_json`, reported at its path under every `on_drop` mode
  (`"error"` raises), and flagged by `validate_json_safe`.

- **An ontology document's own top level is read for its shape**, as its rows
  are. `OntologyConfig` is a closed key set, so a misspelt section is refused
  by name with the nearest one (`entites:` is asked about `entities:`) instead
  of loading with nothing in it. `overlay:` is refused with the rest: an
  overlay is a component a reader is handed, not a key a document configures,
  and the field is gone. `id:` must be a non-empty string; written `null` it
  is refused as missing, a number is refused with a hint to quote it, and the
  empty string, which a registry reserves for *no document configured*, is
  refused. `version:` must be a string, so `version: 1.10` is refused instead
  of loading as `'1.1'`; written `null` it takes its default `"1.0"`. Each is
  a `ValidationError`, through `load_ontology` and `async_load_ontology` both,
  and `load_ontology({})` no longer raises the constructor's `TypeError`.

- **Every row of an authored ontology is read for its shape, and only for the
  keys it reads.** The entity-type, relation-type, entity, assertion and
  taxonomy rows, a literal `object:` and a nested-tree node now check each
  optional value, as the attribute row already did, instead of converting it.
  A value of the wrong shape is refused with a `ValidationError` naming the
  section, the row and the key. That covers:
  - `aliases: Beagle`, which loaded six one-letter aliases (write
    `aliases: [Beagle]`);
  - `symmetric: "no"` and `transitive: "false"`, which loaded as on;
  - `name: 2024`, which was rendered (quote it);
  - a list of pairs given as `metadata:`.

  `null` reads as absent for every key. An optional key takes its default:
  `metadata: null`, `aliases: null` and `materialization: null` no longer
  raise a bare `TypeError` or `AttributeError`, `inference: null` and
  `polarity: null` are no longer refused as the mode `'None'`, and
  `name: null` no longer loads as the word `'None'`. A required key written
  `null` is refused as missing; `type: null` used to load an entity typed
  `'None'`. A section written `null` is empty.

  Every id and reference is one id. That covers an entity's `type`, an
  assertion's `subject` and `relation`, a taxonomy's `relation`, each
  `domain`/`range` entry and `{entity: …}`. A number still names the id it is
  written as, but a list, a mapping or a boolean is refused; under
  `imports:`, `type: [Breed]` used to load as the type `"['Breed']"`. An
  assertion's `id:` is rendered as every id is, and `id: ""` is minted.

  A section must be a list of mappings, so `entities: ["rex"]` and a section
  keyed by id are refused instead of raising `AttributeError`. `imports:`
  must be a list of ids; a bare string used to be read as one import per
  character. A key nothing reads, such as `alias:` for `aliases:`, is
  refused by name. The key sets are published beside `ATTRIBUTE_ROW_KEYS` in
  `dataknobs_common.ontology.loader`: `ENTITY_TYPE_ROW_KEYS`,
  `RELATION_TYPE_ROW_KEYS`, `ENTITY_ROW_KEYS`, `ASSERTION_ROW_KEYS`,
  `LITERAL_ROW_KEYS` and `MATERIALIZATION_KEYS`. An entity's `source:` keeps
  its open key set, since its other keys are the locator into your data. A
  literal's `type:` naming no record field type (`type: number`) is refused,
  as an attribute's `field_type:` is; it used to load as `string`.

- **An `eq=False` `StructuredConfig` compares by identity.** The base carried
  an `__eq__` generated over its own fields, of which it has none, and a
  subclass declaring `eq=False` inherited it, so any two instances of one class
  compared equal whatever they held. The base is now `eq=False` itself, so such
  a subclass compares by identity, as `eq=False` means on any other dataclass.

- **`DataclassSweep.probe_hashability` reports a type whose `__hash__` is
  `None` as `"unhashable"`**, answered from the class without building one. It
  reported `"raises"`, the verdict for a type that claims `Hashable` and fails
  at the call.

- **`DataclassSweep` builds a set field with one member.** Its witness for a
  `set` or `frozenset` field was always empty, so a type that refuses an empty
  set of values from its vocabulary could not be built and was reported
  unconstructible rather than measured. The member is the element type's own
  witness when that is hashable (a `Literal` gives its first value), and the
  set is empty otherwise, as before.

- **`AliasSource` says where each item's text came from.** Its
  `source_field` is the inner source's own answer, spelled as the inner
  spells it, or `None` over an inner source that has none. It used to have
  no `source_field` at all, so an index built over it recorded `None` on
  every row. Each surface form it yields carries `source_field` set to
  `aliases_field`, because a form's text was read from that key and not
  composed from the inner source's fields. The canonical item carries
  nothing and keeps the source's answer. Forms still share the entity's id
  and still collide in a store keyed on id; the row that survives now names
  the field its text is in. A form row's answer is a metadata key, which is
  on the row, while the canonical row's answer names the inner source's
  fields.

  **An `aliases_field` containing a comma is refused** with `ValidationError`
  at construction. The store reads `source_field` as comma-joined field names,
  so such a key would name fields no record carries. It is reachable only by
  constructing `AliasSource` directly; an `index:` block always uses
  `dk_alias_forms`. To migrate, rename the metadata key the inner source
  writes its forms under. The check is `refuse_unjoinable_field_name`, in
  `dataknobs_common.index`, and `dataknobs-data`'s table sources use the same
  one.

- **`FieldType.lookup(value)`: one reading of a declared record type.** It
  returns the member a value names (the member itself, or its name in any
  case) and `None` for anything else, leaving whether that is an error to the
  caller. The ontology loader and `dataknobs-data`'s schema reader both read
  a type through it, where each had its own case fold and the two had already
  drifted: one took a member and the other refused it.

- **An attribute's `field_type:` is read.** The published documents write
  `{type: number, field_type: float}` for a vocabulary type that has no record
  type of its own, and the loader never read the key, so every one of those
  attributes loaded with `field_type=None`. An explicit `field_type:` now
  supplies the record type for a `type:` that names none, in any case or as
  the `FieldType` member, and `type: String` derives `STRING` where it used
  to derive nothing; `value_type` keeps what the author wrote. An attribute
  with no `type:` reads as `string`, and its `field_type` is now `STRING` to
  match, where it was `None`. An assertion literal's `type:` is read by the
  same function, so `{value: 3, type: Integer}` and `{value: 3, type:
  FieldType.INTEGER}` are now `INTEGER` literals where both used to fall back
  to `STRING`. A literal whose `type:` names no record type still reads as
  `STRING`, unchanged. An attribute that is not a mapping, an `attributes:`
  written as a mapping, and a `resolver:` section that is not a mapping used
  to raise a bare `AttributeError`, which no door documents. They now raise
  `ValidationError`, and `attributes: null` reads as no attributes rather
  than raising `TypeError`. `resolver: {rungs: (...)}`, a tuple, is read as
  a list is, where it was refused as "must be a list, got tuple"; only a
  document built in Python can write one.

- **`Taxonomy.has_edge_annotations()` asks about this axis's edges, not the
  vocabulary's relation.** It narrowed the assertion source by relation alone,
  which answered `True` in two cases where every edge of the axis is bare and
  always will be — the exact wrong answer the member was added to prevent, and
  one now reachable through the member itself rather than through
  `assertions is None`.

  - **A stated negation counted.** The read passed a bare `relation=` where
    `edge_criteria()` exists to pin `polarity=Polarity.ASSERTED`, whose own
    docstring names this failure: *"a query that does not narrow returns a
    stated negation as an edge."* A document whose only assertion under the
    relation is `NEGATED` has nothing written on any edge, and
    `parent_edges()` agreed while this answered `True`.
  - **An assertion belonging to another axis counted.** Two axes may share a
    relation — a live column axis landing beside a legacy assertion axis over
    the same edge name is what a migration looks like — and the probe read
    the whole vocabulary.

  It now asks what `parent_edges()` reads: an **asserted** edge under this
  axis's relation whose subject is a node of this axis and whose object is a
  parent of it here. Defined by calling `parent_edges()`, so the two cannot
  drift.

  Note what this is *not*. A `kind: column` axis is **not** an axis on which
  nothing can be written: its edges come from the table, but an assertion
  landing on one of them annotates it, measured at 1. Deciding the question
  on the axis's backing would answer `False` for an axis demonstrably
  carrying an annotation — the same class of wrong answer in the other
  direction.


- **`Ontology.taxonomy`, `AsyncOntology.taxonomy`, `Taxonomy.walk`,
  `Taxonomy.subtree_keys` and `Taxonomy.inherited_attributes` document what
  they raise.** Each of the five refuses, and a caller meets the class rather
  than the private function that constructed it, so the `Raises:` section
  belongs on the member a caller holds. Both `taxonomy` accessors raise
  `NotFoundError` for an axis the vocabulary does not declare **and**
  `ValidationError` for two unrelated reasons -- a declared axis whose
  `materialization` asks for a copy of every entity on it, and one declaring
  `materialization.structure: materialized` that the ontology carries no copy
  of, which escapes through `structure_for`. Both are the halves a reader
  would not predict from the member's name. The four asynchronous twins whose
  docstrings point at their siblings are unchanged: the contract is written
  once, where the pointer leads.

- **A relation type's `domain:` or `range:` refuses a bare string rather than
  reading it as its characters.** `domain: Person` is what a hand-edited file
  carries, and `frozenset("Person")` is six one-character type names -- so the
  reference check above reported `domain: 'P'` against a declared list holding
  the exact word the author wrote. Refused naming the scalar, as
  `index.fields` is refused one package over for the same shape. Endpoints are
  also stored as `str` per element, because `entity_types:` is keyed by
  `str(id)`: an endpoint left uncoerced resolved at load and matched nothing
  after it.

- **`AliasSource` reads a bare-string alias value as one form, not as its
  characters.** `ALIAS_FORMS_KEY` is declared list-valued and the family
  publishes the rule on `NODE_ID_KEY` -- *"a reader takes a bare string as one
  node rather than as its characters"* -- and this class, the key's only
  published reader, iterated the value directly. A consumer-written
  `{ALIAS_FORMS_KEY: "ACME"}` yielded four one-character items, all carrying the
  entity's id, so a store keyed on id kept one row holding `"E"` and the entity
  could no longer be found by its own name. Only a consumer-supplied source can
  reach it, since the in-tree writer always writes a list -- which is the
  population that cannot read the constant's docstring at the point of failure.
  A mapping is logged and dropped rather than iterated into its keys: there is
  no reading under which those are surface forms. The rule is now restated on
  `ALIAS_FORMS_KEY` itself.

- **`EntitySourceIndexSource` streams the enumeration it validated at
  construction.** `__post_init__` refuses a source answering `declares is None`,
  on the argument that an index over it would be *silently partial*;
  `stream_items` then asked again and wrote `or frozenset()` over the answer, so
  a source answering a set at construction and `None` at the read produced
  exactly the empty index the refusal exists to prevent -- and skipped the
  undeclared-type refusal on the same path. Both refusals now bind the read.

  The **whole description** is read once, at construction, and every later use
  reads what was kept -- `source_id` included, which the all-empty report
  above would otherwise have re-asked for. `describe()` builds a fresh value
  on every call and the protocol promises nothing about two of them agreeing,
  so a report naming the id read the second time names a source no refusal
  ever looked at.

- **`EntitySourceIndexSource.source_field` is spelled the way its reader parses
  it.** Composed with the display separator, it wrote a grammar nothing parses
  into a key that is split on commas, and tied the key's encoding to a cosmetic
  choice. Comma-joined now, independent of `join`.


- **The authored entity sources answer the guard their description
  declares.** `MappingEntitySource` and its async twin report
  `Capability.SURFACE_FORM_LOOKUP` from `describe()` and had no `supports`
  member at all --- and `require_capability` / `supports_capability`, the
  pre-call guards this surface tells a consumer to use, duck-type on that
  member and read its absence as *no*. So the guard refused the one source
  that always folds, for the capability it is built around. Both twins take
  the contract from `CapabilityMixin` now, over a single constant that the
  index building the description also reads, so the two answers cannot
  drift.

- **`supports_capability` is in `dataknobs_common.capabilities.__all__`**
  alongside `require_capability`. It was reachable by name and absent from
  the export list, so the non-raising half of a documented pair was missing
  from `import *` and from anything reading the module's declared surface.

- **A source publishing an index member in the wrong flavour is refused by
  name.** `AliasSignal` checks `isinstance(..., AliasFormSource)` before asking
  for alias forms, and its asynchronous twin checks the asynchronous protocol
  --- but both protocols spell the member `by_alias_form`, and a
  runtime-checkable protocol compares member *names*. Either check therefore
  passed for either flavour, so a synchronous source in `AsyncAliasSignal`
  raised `TypeError: object frozenset can't be used in 'await' expression`
  from inside a cascade, and the mirror case raised `'coroutine' object is not
  iterable` alongside a *coroutine was never awaited* warning. Both now raise
  `ValidationError` saying which flavour was found and which was wanted. A
  source that simply *lacks* the member still yields the empty answer it
  always did --- a vocabulary may legitimately declare no aliases, and that is
  a different fact from a misconfigured one.

- **A `normalizer` that is not callable is refused where it was supplied.**
  Every rung takes it straight from its config dict, and a configuration
  document cannot write a callable --- so `normalizer: "casefold"`, the
  obvious thing to write, is a string. A string is truthy: it passed every
  guard and raised `TypeError: 'str' object is not callable` at the first
  query, from inside the fold. Both bases now refuse it at construction, which
  covers every rung and both flavours; `LexicalSignal` refuses its `scorer` on
  the same grounds. The path is refused, not resolved: turning a dotted path
  into the function it names would let a document reach any importable
  callable, which is a wider decision than this one.

- **A negative `k` is refused rather than read as counting back from the end.**
  Every rung's cut to `k` is a list slice, so `k=-1` returned all but the *last*
  entity: not an error, not the empty list, and indistinguishable from a rung
  that genuinely found that many. Nothing upstream validates it --- a resolver
  takes `k` as a keyword and hands it down untouched --- so `declared_candidates`
  now raises `ValidationError`, which refuses it for every rung that assembles
  through it. `k=0` is a real request and still answers the empty list.

- **A closing `SyncLoopBridge` no longer destroys work that is still running
  on its loop.** Teardown drained the loop's async generators and nothing
  else, so any task still pending when the loop stopped was destroyed by
  `loop.close()` with its `finally` unrun — the only report being
  `Task was destroyed but it is pending!` on stderr, while whatever that
  `finally` would have released (a pooled connection, an open transaction, a
  lock) stayed held. Two ordinary shapes reached it: a coroutine that spawned
  a task and returned without awaiting it, which leaks one from a wholly
  *successful* `run()`; and a coroutine cancelled by `run(..., timeout=)`
  whose cleanup awaits more than once, which is what realistic cleanup does.
  `close()` now cancels what is still running and waits for it to unwind
  before closing the loop, so `run()`'s documented "not abandoned mid-flight"
  holds on the close path as well as the timeout path. The wait is bounded at
  five seconds — `close()` joins the loop thread, so an uncancellable task
  would otherwise hang the closing caller indefinitely — and a task that
  outlasts it is logged by name. Teardown therefore costs a loop iteration
  rather than nothing; a holder that cannot afford that already had the
  remedy of wrapping `aclose()` in `asyncio.to_thread`.


- **A bare `ScopeAuthority` meant `ScopeAuthority[Any]`, not `[str]`.** The
  alias was spelled with a PEP 695 `type` statement, which declares a *fresh*
  parameter in the alias's own scope — unbounded, undefaulted, and shadowing the
  module-level key parameter it was spelled the same as. PEP 696 defaults reach
  `type` statements only at 3.13 and the floor is 3.12, so the default was not
  expressible in that form; an explicit `TypeAliasType` carrying the key as
  `type_params` restores it while keeping the lazy evaluation the union needs.
  The regression was silent in a suite that binds `str` everywhere, which is
  what the new `assert_type` fence in the source exists to catch.

- **`inherited_attributes` truncated silently on an undeclared *ancestor*.** An
  absent anchor was refused and an absent parent was not, so a schema read off a
  partial type store came back short with nothing to say it was short — the same
  collapse of *declares nothing* into *is not here* that the anchor's refusal
  exists to prevent. Both ends are now refused by one rule, and the refusal
  names the type asked about alongside the one that is missing.

- **`requires_elasticsearch` skips a cluster that cannot host a test index,
  instead of letting the suite time out against it.** `is_elasticsearch_available()`
  probed a TCP connect and nothing else, so it reported available for any
  listening port. A cluster whose disk is over the high watermark is exactly
  that: it accepts the connection, answers `/` in milliseconds, and reports
  `green` cluster status until the moment the suite asks for its first index —
  which the disk-threshold decider then declines to place, leaving the client
  to time out. The marker exists so an unusable cluster *skips*; against this
  one it delivered four failures that named a read timeout and nothing about
  the cause.

  The probe now also reads `GET /_health_report` and requires `master_is_stable`,
  `disk` and `shards_capacity` to be green, with `shards_availability` allowed
  green or yellow — a one-node cluster hosting a replicated index sits at
  yellow permanently, so refusing it would skip every ordinary run. A cluster
  predating the health API (Elasticsearch below 8.7) answers 404 and falls
  back to the `yellow`-or-`green` cluster status `wait_for_elasticsearch()`
  already used, so an older cluster is judged by the criterion it can answer
  rather than skipped wholesale. `requires_real_elasticsearch` gains the same
  term through the same probe, and both markers now share one evaluation of
  it, as the Postgres pair already did.

  The skip names both terms — *"Elasticsearch unreachable, or not in a state
  to host a test index"* — because a skip against a cluster the developer can
  see running is otherwise unexplainable from the skip line.

- **A malformed HTTP response no longer escapes a service probe as a collection
  error.** The probes decode JSON over `urllib`, which raises
  `http.client.HTTPException` — not an `OSError` — for a response that is not
  HTTP, or is truncated mid-body. None of them caught it, and they are
  evaluated inside a `skipif` at *import*, so the escape was not a failed probe
  but a collection error taking the module with it. Three bodies had each
  written the same request-and-decode sequence, spelling the catch set two
  ways; there is one body now and its catch set is the union. The probe that
  POSTs — `is_ollama_model_usable`'s canary — reaches it through an accessor
  rather than a request of its own, because a probe that asks a service to *do*
  something fails in the same ways as one that only reads, and the body that
  wrote its own request is the one whose catch set drifted.

  `is_ollama_model_usable` also read `body.get("message")` off whatever JSON
  came back. A well-formed JSON *list* has no `.get`, and the `AttributeError`
  that raised is in no catch set — so a service answering the wrong shape
  crashed collection exactly as a malformed one did. It checks the shape first
  now, as `is_ollama_model_available` already did.

- **`MembershipOracle`'s return documentation reaches the rendered reference.**
  The `Returns:` block describing what `memberships()` answers with sat in the
  protocol's *class* docstring, where a class returns nothing — so the site's
  generated reference dropped it, and a strict build reported four warnings
  against it. It now sits on `memberships()`. Nothing rendered the class until
  this release put the name on the package door, which is why a docstring
  written against a convention it did not follow went unreported: a docstring
  nothing renders is a docstring nothing checks.

- **A slug collision between two nested sources names the tree it collided
  with.** Two `kind: nested` sources mint into one entity store and the
  collision check has always spanned them, but the map from minted id back to
  the path that minted it was rebuilt per source — so a cross-source collision
  found nothing in it and printed the id a second time: `mints id 'billing',
  which 'billing' already minted`. The one thing the reader needed, which other
  tree to go and look at, was the one thing missing. Both doors now mint
  through one core with that map threaded across sources, so the message names
  the colliding node. A collision *within* one tree was already correct and is
  unchanged. Neither case had a test at the ontology door; both do now.

- **A missing required field in an ontology document is refused, not a
  `KeyError`.** Every builder in the loader indexed its own required keys, so
  a row omitting one raised `KeyError: 'type'` — naming the key, no section, no
  row, and **not catchable by the documented contract**, since `KeyError` does
  not descend from `ValidationError` and both doors list only `ValidationError`,
  `ConfigLoadError` and `OSError`. It was the commonest authoring mistake there
  is, and it escaped an `except ValidationError` around the door entirely. All
  ten reads — across `entity_types:`, its `attributes:`, `relation_types:`,
  `entities:`, `assertions:` and `taxonomies:` — now go through one reader that
  refuses naming the section, the field, and the row: by its id where it has
  one, and by the keys it does carry where the missing field *is* the id. The
  refusal is the same shape as the one a malformed `inference:` already got,
  which is what a missing key should have had all along.

- **`Field.copy()` keeps the field's class.** It reconstructed a `Field`
  by name, so a subclass came back as a plain `Field` with everything the
  subclass added silently dropped — `VectorField` lost `dimensions`,
  `source_field`, `model_name` and `model_version`. It now copies through the
  instance, so every subclass is correct without an override.

- **Three ontology value types compare by the relation they name rather than by
  the spelling they were handed.** `RelationRef` is `str | RelationType` — a
  relation id to resolve, or the definition itself — and `relation_id` is where
  this package decides which it was given. The two members `@dataclass`
  generates are comparisons, and they went through nothing: an `Assertion`, a
  `TaxonomyDefinition` or a `ProjectionContext` built from a `RelationType`
  read identically to one built from the id and compared **unequal** to it. All
  three now canonicalise in `__post_init__`, as the two assertion-backed axes
  already did; the doors still take either spelling and `relation` hands back
  the id. No ontology document could produce the pair — the loader coerces with
  `str()` at all three construction sites — so this was reachable only from
  code building these types itself, holding a `RelationType` it had just looked
  up, which is the ordinary way to build one.

  `Assertion` and `TaxonomyDefinition` are unfrozen, so their `__hash__` is
  None and only equality was ever at stake. `ProjectionContext` is frozen with
  equality on, so it claims `Hashable` — and it still raises at `hash()`,
  because `depths` and `types` are mappings. Canonicalising the relation
  removes one reason a frozen holder withholds its hash and not the others.

- **`relation_id` is exported from `dataknobs_common.ontology.model`**, beside
  the `RelationRef` alias it resolves, rather than from `.sources`. It opens
  nothing and awaits nothing, so `model` is where the module's own rule places
  it — and `sources` imports `model`, so a dataclass in `model` canonicalising
  in `__post_init__` could not have called it where it was. The package door
  (`from dataknobs_common.ontology import relation_id`) is unchanged, and
  `.sources` still binds the name, so no existing import breaks.

### Added

- **`ScriptedHTTPServer`: a real local HTTP server for testing code that talks
  HTTP, and the `scripted_http_server` fixture.** A test scripts answers per
  method and path (status, JSON or raw body, headers, status phrase, delay, or a
  chunked body), as standing answers or for a number of requests, and asserts
  on the requests recorded (method, path, query, headers, body). It runs on its
  own thread, so it serves synchronous and asynchronous clients alike, and
  stopping it closes the connections clients still hold and joins its threads.
  Exported
  from `dataknobs_common.testing` with `ScriptedResponse` and `RecordedRequest`;
  the fixture is a pytest11 plugin.

- **`unittest.mock` is banned in the repository's tests** (ruff `TID251`). The
  files that still import it are listed in the root `pyproject.toml`'s
  per-file ignores, each with what it mocks.

- **`at_loop_shutdown(callback)`** (`dataknobs_common.loop_shutdown`) runs a
  coroutine on the running event loop as that loop shuts down, while it is
  still running, so connections kept per loop can be closed on the loop that
  owns them. It works with any runner that calls `loop.shutdown_asyncgens()`:
  `asyncio.run()`, `asyncio.Runner` and pytest-asyncio do. The returned
  `LoopShutdownHook` can be cancelled from any thread.

- **`unknown_keys_error`: the unknown-key refusal for open keyword arguments.**
  A constructor that takes `**config` can raise the `ConfigFieldError` that
  `_UNKNOWN_KEYS = "raise"` gives a config class, near misses and hints
  included.
- **`StructuredConfig._KEY_HINTS`: what a refused spelling meant.** A class with
  `_UNKNOWN_KEYS = "raise"` maps another library's name for a setting to its
  own (`{"base_url": "api_base"}`), and the refusal suggests it where no near
  miss would be found. The spelling stays refused. Merged across the MRO.
- **`make_elasticsearch_corpus`, a seeded Elasticsearch index that tests which
  only read share.** `corpus(name, seed)` seeds the index once per test module
  and name, refreshes it once, and returns the same config to every later
  caller; the index is deleted when the session ends. After each test the corpus
  is compared with how the seed left it: a test that wrote errors in its
  teardown, and every later test asking for that corpus errors at setup naming
  the writer. The generic halves are `take_shared_resource` and
  `check_shared_resources` in `dataknobs_common.testing.provisioning`.
- **A count of tests that took a fresh Elasticsearch index and never wrote to
  it.** The `dataknobs_common.testing.provisioning` pytest plugin is inert until
  `DK_PROVISIONING_RECORD` names a file. Then each index
  `make_elasticsearch_test_index` hands out is fingerprinted as the test's call
  phase begins and ends. A test whose index existed when the call began and was
  unchanged when it ended is counted, per file, in a JSON record written at the
  end of the session. The record is the same under pytest-xdist as without it,
  and it says how many tests were skipped because Elasticsearch was unreachable,
  since a count taken then would fall. `take_fresh_resource(label, fingerprint)`
  is how a factory fixture reports a resource.

- **`testing.elasticsearch_index_fingerprint(host, port, index)`** returns an
  `IndexFingerprint`: the primaries' indexing and delete totals, the settings,
  mapping and alias versions, the state, and whether the index exists. Two
  readings differ exactly when the index was written in between, closed or
  remapped included; a search, count or refresh moves nothing. A node that
  cannot answer raises `ConnectionError`.

- **`testing.error_names_in(package)`** returns the error names a package's raise
  sites use, read from its modules, for `assert_no_broad_except_in_error_text`.
  A guard given it covers a new error class the day it is added, one from another
  dataknobs package included; `also=` adds other packages. A module that cannot
  be imported fails the call; `skip_modules=` exempts one.

- **`PluginUnavailableError`, for a plugin a registry knows of but cannot
  create here.** Raised by `PluginRegistry.create`, `create_async`, `get`
  and `get_async` for a key declared with `declare_unavailable`, whose
  message says it is not available here and why, in the same words on every
  lane. It is both a `NotFoundError`, which a registry raises for a key it
  cannot create, and a `ValueError`, which the helpers in front of
  registries promise for a configuration problem, so an `except` of either
  kind keeps catching it. On `create`, a registry with its own
  `not_found_exception` keeps raising that type. The metadata
  `declare_unavailable` attaches is the plugin's: a later `register` with no
  metadata keeps it.

- **`surfaced_cause`, `create_surfacing` and `create_surfacing_async`: the one
  answer to "may a caller see this factory's error?".** A `PluginRegistry`
  bounds a factory's failure and keeps the factory's error on `__cause__`. A
  helper in front of a registry that reads `__cause__` back by type undoes
  that, because a `ValueError` dataknobs wrote and one a driver raised with a
  DSN in it are the same type. `surfaced_cause(exc)` decides by who wrote the
  text instead: it returns the cause when a registry or another part of
  dataknobs wrote it and its words have not changed since, else `None`. A
  registry's error a factory amends before re-raising -- appending the
  connection URL it tried -- is therefore no longer shown as the registry's.
  `create_surfacing(registry, *, subject, unknown=None, key=None, config=None,
  **kwargs)` is the shared body of such a helper: the registry's miss becomes
  the helper's own `unknown(error)` text, a `PluginConfigError` is raised as
  built, an error dataknobs wrote arrives as itself, and anything else a
  factory raised is bounded to `"Failed to create <subject> '<key>' (<type>)"`
  — a `ValueError` or `ValidationError` as `FactoryValueError`; a
  `ResourceError`, `TimeoutError`, `ConcurrencyError`, `SerializationError`
  or `ConfigurationError` as a bounded error of the same family; anything
  else as the registry's bounded `OperationError`. A nested registry's
  bounded failure passed through by an outer one is raised as itself, naming
  the inner key. `create_surfacing_async` is its
  twin over `create_async`. The plugin-registry guide's *Wrapping a registry
  in a helper* section shows the pattern.

- **`FactoryValueError(ValidationError, ValueError)`.** The bounded stand-in
  for a `ValueError` or `ValidationError` a factory raised in its own words. Caught by
  `except ValueError`, which is what the helpers built on `create_surfacing`
  promised before, and by `except ValidationError`. `context` carries `key`,
  `registry` and `cause_type`.

- **`assert_no_cause_read` in `dataknobs_common.testing`.** A source scan that
  fails on every read of an error's chain outside an allow-list of reviewed
  readers — not only in `except` handlers, since a helper taking the
  exception as a parameter reads it just the same. A read is a load of
  `__cause__` or `__context__`, a string naming either (`getattr(exc,
  "__cause__")`), or a `traceback` formatter, which renders the whole chain —
  through the module under any alias it is imported as. Reading only `type(x.__cause__)` is not flagged. An allow-list entry matching nothing is
  an error. `assert_no_broad_except_in_error_text` now reads through a raise
  wrapped in a marking call, so marking a raise does not hide it from that
  guard.

- **`word_spans` and the `words` tokenizer: the default tokens with an in-word
  apostrophe kept.** `word_spans(text)` joins the tokens `token_spans` returns
  where one U+0027 or U+2019 sits between two of them, so *don't*
  and *what’s* are one token each; `apostrophes="clitic"` starts a token at
  each such apostrophe instead (`don` `'t`). A trailing or doubled apostrophe
  stays a boundary, and tokens are slices of the text. Registered in
  `TOKENIZERS` as `words`, so a configuration writes `tokenizer: words` or
  `{name: words, apostrophes: clitic}`; an unknown key or mode is refused with
  `ValidationError`. Also exported: `in_token(text, index)`, the one rule
  every token boundary in `dataknobs_common.text` asks;
  `is_token_boundary(text, index)`, whether a token straddles a gap, so
  `text[start:end]` is a whole word exactly when both ends are boundaries;
  and `ApostropheMode`. All are re-exported from
  `dataknobs_common.entity_resolution`.

- **`dataknobs_common.clock`: one read of the current time, and a seam a
  test fixes it with.** `utc_now()` returns the current time as an aware UTC
  `datetime` and `now_iso()` as an ISO 8601 string; with no clock set they are
  `datetime.now(UTC)` and its `isoformat()`. `use_clock(clock)` sets the clock
  for the current context, so it reaches every aware stamp made under it,
  dataclass defaults included, and restores the previous clock when the block
  ends. `asyncio` tasks, `asyncio.to_thread` and
  `asyncio.run_coroutine_threadsafe` carry it; `loop.run_in_executor`, a
  `ThreadPoolExecutor` worker, a bare thread and the `aiter_sync_in_thread`
  producer read `system_clock`. A clock returning a value in
  another zone is read as UTC, and one returning a naive value is refused
  with `ValueError`. Every aware timestamp in `dataknobs_common` (provenance
  records, `Event.timestamp`, `Subscription.created_at`) reads it; the
  registries' `registered_at`, an epoch float from `time.time()`, does not. Import the
  names from the module; they are not exported from `dataknobs_common`.

- **`dataknobs_common.testing.FixedClock`.** A clock that returns the instant
  it holds, with `advance(delta)` and `set(at)`; `set` accepts an earlier
  instant, so a test can reproduce a wall clock corrected backwards. A naive
  instant is refused with `ValueError`, and anything other than a `datetime`
  with `TypeError`. It works under `use_clock` and wherever a constructor
  takes a clock.

- **`dataknobs_common.provenance`: provenance records outside bots, frozen.**
  `SourceReference`, `ToolInvocation`, `LLMInvocation`, `RevisionRecord` and
  `ProvenanceRecord`, with `create_provenance`, move here from
  `dataknobs_bots.artifacts.provenance`, which re-exports the same objects, so
  content written with a model can record its sources, tools, model calls and
  revisions without dataknobs-bots. The records are frozen dataclasses: a
  field holding several values keeps a tuple of any iterable it is given, and
  refuses a single string; `creation_context` and `parameters` hold a frozen
  copy of the mapping given, a `FrozenMapping` (nested dicts frozen too,
  nested lists held as tuples), so neither the caller nor a reader can change
  it, and `to_dict` returns plain, new dicts and lists. The three records
  holding no mapping are hashable; `ToolInvocation` and `ProvenanceRecord`,
  and any frozen dataclass subclassing them, declare themselves unhashable.
  `from_dict` reads a stored `null` mapping as empty. A revision is a new record, made with
  `dataclasses.replace`. Three optional fields describe a part of the content
  rather than the whole: `LLMInvocation.invocation_id`, and
  `RevisionRecord.part`, `after` (`""` where the part was removed, `None`
  where not recorded) and `sources`. Each is written by `to_dict` only when
  set, so a record that uses none of them serialises exactly as before and a
  stored record reads back unchanged. `create_provenance` takes its optional
  fields as typed keywords (any iterable, any mapping) rather than
  `**kwargs`. `from_dict` reads any mapping. A timestamp left unset reads
  `dataknobs_common.clock.now_iso`. Import the names from the module; they
  are not exported from `dataknobs_common`.

- **`dataknobs_common.reply_schema`: JSON Schemas for a model's reply, closed
  by construction.** `strict(properties)` builds an object from a mapping of
  name to schema, listing every property in `required` in the order given and
  setting `additionalProperties` to false; `array(items)` and `STRING` add no
  object of their own. A schema composed only from them is closed at every
  depth, which is the form OpenAI's strict mode (`LLMConfig.response_schema_strict`)
  and Anthropic ask of every object, where an open object is refused with a
  400. Closed is not accepted: a keyword a caller adds, such as a length or
  count bound, may still be refused by a vendor. Each part is rebuilt with
  `as_data`, so a built schema shares no container with its parts, with
  another schema or within itself, and comes out as `json` writes it (a set as
  a sorted list). A part that is not a mapping raises `TypeError`, and one
  holding a value JSON cannot write raises `SerializationError` naming the
  property. `STRING` is frozen. Import the builders from the module; they are
  not exported from `dataknobs_common`. `jsonschema` joins the package's dev
  group, for the tests that validate what the builders produce.

- **`sanitize_and_report`: what `sanitize_for_json` returns and what it would
  report, in one walk.** It returns `(data, dropped)`, the two answers
  `sanitize_for_json` and `validate_json_safe` give, for a caller that decides
  by the report what to do with the data and would otherwise walk the value
  twice, calling each `to_dict()` twice. Nothing is logged or raised.

- **`as_data` and `fields_data`: values as data, refused rather than dropped.**
  `as_data(value, *, using=None)` walks a value into JSON-shaped data for a
  value that must arrive whole, such as a reply made of nested frozen
  dataclasses. Where `sanitize_for_json` drops what it cannot convert, it
  raises `SerializationError` naming the path (`value.notes['tare']`, also in
  `context["path"]`). It uses a dataclass's own `to_dict()` before its fields,
  carries a set as a sorted list and any `Mapping` as a dict with text keys
  written as `json.dumps` writes them, and refuses two keys that would be
  written the same, a NaN or infinite float, and a value that holds itself.
  `using` is a per-call table of serialisers by type (exported as `Using`),
  applied at every depth but not again to a serialiser's own result.
  `fields_data(value, **replaced)` is a dataclass's fields with some given in
  place of their value, refusing a name that is not a field. Both run on one traversal with
  `sanitize_for_json` and `validate_json_safe`, each a policy over it.

- **A source says which state of its vocabulary is answering.**
  `EntitySource.revision()` and `AsyncEntitySource.revision()` (awaitable on
  the async twin) answer an opaque string that changes when what the source
  resolves changes, so a caller can store it beside a link and detect a later
  change. A source that can answer declares the new
  `Capability.SOURCE_REVISION`; one that cannot answers `None`.
  `MappingEntitySource` and its twin declare it and answer the document's
  version, `@`, then a SHA-256 of the entities they hold, variants included,
  digested when the source is built. Both take a new keyword-only `version=`,
  which `load_ontology` and `async_load_ontology` pass from the document; a
  source built in code without one answers the bare digest. An entity holding
  a value no digest can identify, such as a lambda in its `metadata`, now
  fails the source's construction with a `TypeError` naming the field. The
  normalizer is not part of the revision. Compare answers for equality; do not
  parse them.

- **A loaded vocabulary does not change.** The ontology's value types --
  `Entity`, `EntityType`, `RelationType`, `AttributeDef`, `Assertion`,
  `Literal`, `Provenance`, `SourceRef` and `ResolutionRef` -- are frozen, so
  assigning a field raises `FrozenInstanceError`; they still compare field-wise
  and are still unhashable. Their collections are immutable: `aliases`,
  `attributes` and `enum_values` are tuples, and `metadata`,
  `SourceRef.locator` and `ResolutionRef.corpus` are a `FrozenMapping`, frozen
  all the way down, and `RelationType.domain` and `range` are frozensets. A
  list, set or dict handed to a constructor is converted, so a caller passing
  one still works, but a `str` handed for a sequence field -- `aliases="x"` --
  raises `TypeError` rather than becoming a tuple of characters.
  `dataclasses.replace` derives a changed entity. `MappingEntitySource`,
  `MappingAssertionSource` and their async twins copy the mapping or sequence
  they are built from, so a change the caller makes to it afterwards reaches
  no member. Together these keep `get()` and the lookups, which are built once
  at construction, answering from one state, and no container can move a
  source's `revision()` away from what `get()` returns. A mutable leaf is held
  as given -- a `bytearray` in `metadata`, a `Literal`'s `value` -- and can
  still change. **A list under `metadata:` reads back as a tuple**, so
  `entity.metadata["tags"] == ["a"]` is `False`; compare against a tuple.
  **The frozen values are not JSON**: `json.dumps(entity.metadata)` and a
  dump of `dataclasses.asdict(entity)` raise `TypeError`; serialize
  `thaw_structure(entity.metadata)`.

- **`freeze_structure(value)`, `thaw_structure(value)` and `FrozenMapping`**,
  exported from `dataknobs_common` beside `copy_structure`. `freeze_structure`
  rebuilds containers immutable: any mapping becomes a `FrozenMapping`, any
  list or tuple a tuple, a set a `frozenset`, and any other value passes
  through. A subtree shared between two places is frozen once and stays
  shared, and a structure that holds itself is refused with `ValueError`
  naming where, rather than reproduced. `thaw_structure` is the inverse --
  plain dicts, lists and sets -- for serializing a frozen value or changing a
  copy of it. `FrozenMapping` refuses writes, freezes what it is constructed
  from, equals any mapping with the same items, is unhashable, and pickles
  and deep-copies, which `types.MappingProxyType` does not.

- **`fingerprint_value(value, *, path="value")`**, exported from
  `dataknobs_common`: a SHA-256 of any value's content by the canonical
  encoding `StructuredConfig.fingerprint()` uses. Unlike a config fingerprint
  it encodes NaN rather than refusing it, since two values that both hold NaN
  hold the same content. `fingerprint()` is unchanged. The cost of
  `fingerprint_value` follows the distinct containers a value holds, not the
  paths to them: a subtree reached by several paths, as a YAML anchor builds,
  is digested once.

- **Variants of an authored form, in `dataknobs_common.text`.** `generate`
  makes a form's variants from named rules, each rule seeing what the rules
  before it made, and `admit` keeps the variants that make no collision the
  authors did not: a variant is refused when an entity that does not hold its
  source form would hold it, and the refusal is returned with the entities it
  would have met. The default rules, `DEFAULT_RULES`, are English:
  `drop_parentheticals`, `ampersand`, `slash_or` (not in a form holding a
  digit) and `inflect` (the last word, singular to plural and back, by the
  regular endings; regular endings misread a few words, *News* as the plural
  of *New*, so `{rule: inflect, keep: [...]}` and `inflect_keeping` name words
  to leave alone). `camelcase`, `hyphen`, `split`, `parenthetical` and
  `strip_prefix` are built in and off by default; `strip_prefix` reads the
  prefix from a field of the context the caller hands each form. Rules are
  named in `VARIANT_RULES`, a `PluginRegistry`, so a configuration names them
  and a consumer registers rules of their own; `rules_from_config` builds a
  list of rule specs and refuses an unknown name or parameter by name.
  `dataknobs_common.text` is now a package of two modules, `scan` and
  `variants`, and every name stays importable from `dataknobs_common.text`.

- **An ontology document's `variants:` section.** A list of rule specs; each
  door that binds an authored vocabulary -- `load_ontology` and
  `async_load_ontology` -- admits the variants of every entity's name and
  aliases with its own fold, over the whole document, and appends them to the
  entities' aliases. `Ontology.variants` carries what was admitted and
  refused (`None` with no section), and each load logs the counts at INFO and
  each refusal at DEBUG. No section, no variants. `with_variants` does the same
  for entities a caller holds in code, and `apply_variants` is the one call
  every door makes. `OntologyParts.variant_rules` carries the built rules
  (`None` with no section) and leaves `declared_entities` as authored, and
  `assemble_ontology` / `assemble_async_ontology` take the report as
  `variants=`.

- **`StructuredConfig.fingerprint()`: a stable key for a config that is not
  hashable.** The SHA-256 of a canonical encoding of the config's class and
  field values. Configs of one class whose fields hold equal values share it,
  as Python compares them: set and mapping order, `1` against `1.0`, one
  instant in two time zones. Configs whose class or field values differ do not.
  It is stable across processes, and a credential in the config does not
  appear in it. It follows field values, so it does not follow an `__eq__`
  written by hand or the identity `eq=False` gives. Containers, nested configs,
  plain dataclasses, enum members, numbers, dates, paths, UUIDs and byte
  strings are encoded by value, and types and module-level functions by import
  path. A value nothing identifies, such as a lambda, a bound method, a live
  client or an instance of a class defined inside a function, is refused with
  `TypeError` naming the field, as is a config whose own class is defined
  inside a function; NaN, a container holding itself, and a
  `_fingerprint_value` whose answer asks it about the same value again are
  refused with `ValueError`. Fields with `compare=False` are left out. Two extension
  points: `_FINGERPRINT_EXCLUDE`, a declared policy, leaves fields out, and
  overriding `_fingerprint_value` encodes a value type of the config's own,
  kept apart from a plain value of the same encoding; its answer may depend
  only on the value, since a shared container is read once. The encoding is a
  tree hash, each nested container standing as its own digest, so the cost
  follows the distinct containers a config holds rather than the paths to
  them.

- **`StructuredConfig.merge_inputs(config, kwargs)`**, the one input a
  `StructuredConfigConsumer` makes of a configuration mapping and keyword
  arguments. The default is the merge it always did, a keyword replacing the
  mapping's value; a config whose key means two things by its value
  overrides it to sort each side first.

- **`naming_refusals(origin, context=...)`** says where a refused
  configuration came from. A component refuses its own configuration without
  knowing who configured it, so a database backend built for an ontology
  binding names its table and nothing the ontology document's reader would
  recognise. Construction wrapped in it re-raises a `ValidationError` or
  `ConfigurationError` (a subclass included) as the same exception, its
  message prefixed with the origin and the caller's context merged into its
  own, so its type and attributes survive and an existing handler for a
  subclass still catches it. Any other exception passes through. The origin
  is the caller's text and can hold what the caller tried, so it is never
  vouched for as dataknobs' own: behind a `PluginRegistry` it never arrives.
  A refusal `StructuredConfig` wrote arrives as its own words, bounded under
  the outer key; any other refusal is named by its type alone.

- **An entity's aliases can be indexed in its own row.** `aliases` joins
  `TEXT_FIELDS`, so `EntitySourceIndexSource(onto, fields=("name",
  "description", "aliases"))` composes one item per entity, and its text is
  followed by the surface forms the other chosen fields do not already contain,
  behind a label: `Bolt -- a fastener -- Also called: Hex bolt; Carriage bolt`.
  The slot sits where `fields` puts it, and an entity with nothing to add gets
  no label. "Already contain" is a case-insensitive substring test, so a form
  that is part of a different word (`Eagle` beside `Beagle`) is left out. The
  item's `source_field` reads `"name,description,aliases"`.

  The new `aliases_label` field sets the label: `None` means the default,
  `DEFAULT_ALIASES_LABEL` (`"Also called: "`), and `""` gives the forms bare.
  A label that is not a string, or one given while `aliases` is not in
  `fields`, is refused with `ValidationError`, since nothing would read it.

  The folding is published as `fold_forms(forms, *, beside, label=...)` in
  `dataknobs_common.index`, with `ALIAS_FORM_SEPARATOR` (`"; "`) and
  `DEFAULT_ALIASES_LABEL`, so a caller composing its own source can fold forms
  the same way. The label is used verbatim, with nothing added between it and
  the first form. These, and the helpers `join_non_empty`,
  `refuse_non_sequence_of_names` and `refuse_unjoinable_field_name`, are listed
  in `dataknobs_common.index.__all__` and imported from there; the top-level
  `dataknobs_common` package re-exports that module's classes and protocol
  only. `dataknobs_common.ontology.index_source.DEFAULT_FIELDS` is the default
  `fields`, `("name",)`. `AliasSource` is unchanged: its forms still share the
  entity's id and still collide in a store keyed on id.

- **`IndexItem.source_field`: an item can say where its own text came from.**
  Optional and `None` by default, which leaves the source's `source_field`
  to describe the item, so every existing construction and comparison is
  unchanged. It is for a source that emits items of more than one kind,
  such as a decorator. An index writes it beside the item's text in
  preference to the source's answer.

- **`MappingSource` and `CallableSource` take `source_field`.** Optional and
  `None` by default. It is the name an index records beside every row the
  source writes, as the composing sources already state. Neither source can
  know it, so only the caller can say it. An item's own
  `IndexItem.source_field` overrides it for that item.

- **`aclosing_iter`**, in `dataknobs_common.async_iter` -- `contextlib.aclosing`
  for the population where *is it closable* is not answerable at the call
  site. An abandoned async generator runs its `finally` when the interpreter
  finalizes it, so anything it holds is held across that gap and anything it
  reports there arrives after the consumer has moved on; both are real here,
  in `AsyncPostgresDatabase.stream_read` and `EntitySourceIndexSource`.
  `contextlib.aclosing` cannot express the fix, because it requires an
  `aclose` member and the protocols in this workspace declare `AsyncIterator`
  deliberately -- an `async def` generator function returns its iterator
  without awaiting, so the plain iterator is the signature a structural
  implementation actually has, and one carrying only `__aiter__` and
  `__anext__` makes `contextlib.aclosing` raise `AttributeError` **at the
  exit**, replacing whatever the block was already failing with. So the close
  is conditional on there being one, and nothing is lost where there is not:
  an iterator with no `aclose` has no cleanup to run at a close.

- **`Taxonomy.has_edge_annotations()` and its asynchronous twin --- which kind
  of axis this is.** An empty `parent_edges()` has two readings: *nothing is
  written on this edge*, which is a fact about one node, and *nothing can be
  written on any edge here*, which is a fact about the axis. The documented
  way to tell them apart was `assertions is None`, and that does not survive a
  live binding: a registry constructs an assertion source for every vocabulary
  it loads, so a `kind: column` axis has one that is **empty rather than
  absent** and the field answers `False` for both kinds. Measured over one
  five-row tree on both backings, `assertions is None` is `False` both times
  while the edge read answers 0 and 1 --- so a consumer following the
  instruction got the *wrong* answer rather than no answer. The member asks
  what the vocabulary holds under the axis's **relation**, which is what
  actually decides it, and is named for that rather than for provenance: a
  `materialization.structure: materialized` copy of an assertion axis is
  *bound* and its edges are still assertions, so *was this bound live* answers
  a different question. `assertions` is unchanged.

- **`ResolutionResult.ref()` -- the door onto `ResolutionRef`.** The stored
  form of a resolution was a published type that nothing produced: no signature
  in any package returned one, and a consumer wanting the value four of the
  ontology use cases take as their input assembled ten fields at a time off
  three published types. `ref()` answers one for the winner, or for whichever
  candidate is named, with the rest reshaped as `RunnerUp`s each keeping its
  rung of record's evidence whole. `corpus` is an empty mapping and takes no
  argument: its neighbour `compatibility` already publishes the discriminator,
  so `UNKNOWN` beside `{}` means *nobody looked* and a searched-and-silent
  corpus is a verdict beside an empty mapping. `KeyError` for an id no
  candidate carries, on `explain()`'s precedent; `ValueError` for a resolution
  with no candidates, because a miss has no subject and a reference identifies
  one. A losing candidate carrying no evidence is left out of `runners_up` and
  the docstring says so -- `RunnerUp.evidence` is one required piece, and the
  alternatives are inventing a rung or widening a shipped value type.

  **There is no default subject over an `INCOMPATIBLE` corpus**, and naming
  one is then required. `ranked()` already says the order there is *an
  artifact of the embedder mix* and sends a caller to `compatibility` before
  showing candidates to anyone; this is the one member that reads that order
  *for* the caller, and it reads it into a record that outlives the result and
  demotes every other candidate to a runner-up. Left implicit, the same two
  numbers were too incomparable for `as_distribution()` to divide and
  comparable enough to store as a ranking. The line is drawn at the verdict
  `as_distribution()` draws it at, and for its reason: `UNKNOWN` means nobody
  looked, `UNVERIFIABLE` means nobody could, and neither is a finding that the
  numbers came from different models. A **sole** candidate is not an order and
  is not refused -- the only way past a refusal there is
  `ref(entity_id=candidates[0].entity_id)`, the artifact spelled longhand.
  `ResolutionRef.runners_up` carries the same conditionality in its own
  docstring, where no refusal is available: a list of alternatives has to come
  back in some order, and inventing a different one is a second artifact
  rather than none. The entity-resolution guide's *What a score is, and what
  it is not* says it beside `ranked()`.


- **Rolling a set of tagged rows up onto the vocabulary that placed them:
  `roll_up`, `ontology_support` and the three value types they answer with**, on
  the `dataknobs_common.ontology` door. Reading one row's tags says which
  entities *that row* is about; this asks what a whole page of results is about.
  `roll_up` groups a corpus's tags by node within one axis of one vocabulary and
  answers a `SupportSet` -- every node the rows named that the axis carries, in
  the order they named it, each carrying the row positions that are its
  evidence. `ontology_support` is the same counting one level up, grouped by
  vocabulary and needing no vocabulary loaded at all, which is what a caller
  holding a page of results and no idea what is on it asks first.

  **Three answers rather than one, because a record and a presentation are
  different questions.** `supported` is first-seen order and keeps everything;
  `SupportSet.prune(policy)` is ranked and keeps what a policy selects --
  `MOST_SPECIFIC` drops a node when something below it was named, `MOST_GENERAL`
  keeps only what nothing in the set stands above, and `ALL` is the identity.
  Pruning changes what is presented, never what is reachable, so a pruned node's
  rows stay in `supported`. The ranking is by row count descending with ties in
  first-seen order, and that is not *by specificity*: after `MOST_SPECIFIC` the
  survivors are mutually incomparable by construction, so specificity cannot
  order them. `AT_TYPE` is a member of the enum whose only behaviour is a
  refusal naming the entity source it would need, because reading what a node
  *is* is a source read and a support set holds no source.

  **A name off a row and a name you passed are disposed of differently.** The
  `taxonomy_id` argument is refused when the vocabulary does not declare it --
  somebody typed it, and they are one edit from the right one. A tag naming
  another vocabulary or another axis is filtered silently into
  `unsupported_rows`, and `Ontology.localize` is never even asked about it: a
  drifted corpus is ordinary rather than a mistake anyone can be told about. A
  node id the axis does not carry is *reported* in `unplaced`, carrying the rows
  that named it, so a maintainer can find the tagger.

  **`NodeSupport.above` is not `ancestors()`** -- it holds the nodes of the same
  answer set standing above each entry, nearest first, so an ancestor no row
  named does not appear. It is a field rather than a member because deriving it
  is a hierarchy walk, and that walk happens once in the call that already has
  the vocabulary open rather than every time a projection is read. That is what
  lets `prune` be pure. Rows are positions into the sequence the caller passed,
  ascending and without duplicates, so the argument must be a `Sequence`: a
  generator has no positions to report.

  **A cyclic axis is presented rather than emptied.** Nothing refuses a document
  declaring `A isa B` alongside `B isa A`, so a support set in which two nodes
  each stand above the other is reachable from a valid vocabulary. Both
  selecting policies read `above` with mutual pairs subtracted, because mutual
  ancestry says the two are at the same height rather than one over the other;
  read literally, every projection would empty and a page with evidence for two
  entities would present as a page about nothing.

  **Two flavours of the roll-up: `roll_up` over an `Ontology` and
  `async_roll_up` over an `AsyncOntology`.** Whether an axis carries a node, and
  what stands above it, are reads -- and on the asynchronous flavour both are
  awaited -- so a vocabulary whose structure is backed by rows reaches the
  roll-up through the twin. Everything that is not an `await` is shared between
  them: the grouping, the localizing, the cache scoping and the assembly.
  `ontology_support` has no twin, because it reads the tags' own `ontology_id`
  and holds no vocabulary at all.

  **A walk cache may be spent across axes**, which a bare one may not: a cache
  carries no hierarchy in its key, so one handed to two axes would otherwise
  answer the second from the first's edges with no exception anywhere. The
  roll-up holds the axis name, so it scopes what it forwards. The axis is also
  asked about each node once rather than once per tag that named it, which makes
  a page of many hits naming one entity one membership query rather than many.

  **A local id the vocabulary's `KeyCodec` cannot read costs its row, not the
  answer.** `Ontology.localize` lets a codec's own refusal through unwrapped by
  a documented contract, so over a non-`str` key space a single row tagged
  before the key space changed would otherwise raise out of the whole call. It
  is the same operational class `unplaced` exists for, and its row lands in
  `unsupported_rows`.

  The new `roll-up.md` guide publishes the whole call site, executed verbatim by
  a workspace test.

- **Reading a content row's tags back: `read_node_tags`, `read_node_tags_many`
  and the three value types they answer with**, on the `dataknobs_common.ontology`
  door beside the keys they read. An indexed row written from a vocabulary
  carries which vocabulary, which axis and which nodes it is about; those keys
  already shipped, and nothing read them. `read_node_tags` is a pure function
  over the row's own metadata mapping -- no store, no embedder, no event loop,
  and no vocabulary either, so it works on rows out of a corpus this package has
  never seen. A `NodeTag` carries the three strings and composes the one
  qualified id `Ontology.localize` takes, which is the member that says the
  family's two keys and `qualify`'s one string are the same thing.

  **A row that touched no vocabulary answers `()` and a half-written one
  refuses.** Those are different states: most of a corpus is untagged, so an
  exception there would make every caller wrap the common path in a `try`,
  while a row carrying some of the three keys and not all is a writer that can
  be told. The refusal names the keys that are absent. Presence is read off
  the *value*, so a key whose value is `None` is a key nothing wrote -- the
  argument is a row as the consumer's own store handed it back, and a
  relational or columnar store materialises an unwritten column as a null
  rather than omitting it.

  **A bare string under the node key is one node, and everything else that
  satisfies *iterate it* is refused** -- any `Buffer` (`bytes`, `bytearray`,
  `memoryview`, `array`), a `Mapping`, a `set`, and any scalar that is not a
  string -- naming the key, the type found and every offending position. The
  buffer exclusion is that property rather than a list of types, because a
  list is the types somebody thought of: a `memoryview` is what a driver hands
  back for a binary column and an empty one would otherwise answer `()`. A
  `:` in the ontology id is refused too, because the qualified id is joined
  with that character and split on the first one, so a colon there composes an
  id a *different* vocabulary accepts. This is the last frame that can still
  see the type or the shape: one call later the value is a rendered string,
  and at the cursor a writer's mistake is indistinguishable from a stale id. A
  row with one bad entry refuses whole, so it cannot count as evidence for
  fewer nodes than it declared; `[]` is not a malformation and answers `()`.

  **Over a hit set, `read_node_tags_many` reports rather than raises.**
  `TagReading` holds one entry per position in the order asked, and a second
  field naming every position that was refused -- without which an untagged row
  and a malformed one would both be spelled `()`. `TagReading.require_readable()`
  is the refusal, once, naming every one of them, so the stance is visible at
  the call site rather than buried in a reader.

  A new guide, `content-tags.md`, publishes the worked call site: four hits, of
  which one is about two nodes, one touched no vocabulary, one names an axis the
  vocabulary does not declare, and one was written wrong.

- **`read_alias_forms`**, the read of the family's fourth key, on the same
  door. `ALIAS_FORMS_KEY` says which surface forms a row's entity is known by;
  it shipped with the other three and, like them, nothing read it. It reads
  through the same core the node list does, which is the point: the rule that
  **a bare string is one form rather than its characters** was implemented
  here the whole time and implemented privately, so the reader that had to
  apply it wrote it again and got it wrong -- a `"ACME"` became four
  one-character rows, all under the entity's id, leaving one holding `"E"`.
  One implementation now serves both keys, and each refusal names the key the
  writer actually wrote.

  The key is a parameter defaulting to `ALIAS_FORMS_KEY`, because
  `EntitySourceIndexSource.aliases_key` is a configurable field: a read
  hard-coded to the constant could not open the rows the writer beside it
  produces. A row carrying no forms answers `()`; there is no half-written
  state, because this key describes the entity rather than a placement and has
  no companion key to be absent against.

- **A reference into a section an ontology document declares must resolve, or
  the document is refused.** Eight of them: an entity type's `isa`, an
  attribute's `entity_type`, a relation type's `domain`, `range` and
  `inverse_of`, an entity's `type`, and an assertion's or a taxonomy's
  `relation`. Each names something the same document is responsible for
  declaring in full, so a misspelling is a typo rather than a claim a source
  might complete -- and until now seven of the eight loaded, with a consequence
  that is silence rather than an error: a relation type whose `domain` names no
  type constrains nothing, an entity whose `type` names none is untyped, and an
  axis whose `relation` names none walks an empty graph. Every message names
  the offending value and lists what the section declares.

  **An empty section is no schema rather than an empty one**, so a document
  that leaves its type vocabulary to a source it imports or projects is
  unaffected -- the check does not fire where the target section is empty.
  `relation` resolves against `relation_types:` *union* the declared attribute
  names, because an attribute-valued assertion names an attribute; the
  **section alone decides whether that reference is checked**, so a document
  declaring no `relation_types:` is unaffected however many attributes it
  declares. A `kind:`-bearing `taxonomies:` row is exempt: a column axis reads
  two columns and constructs no assertion, so its `relation:` names what its
  edges *mean* rather than a set of assertions to walk. An assertion's
  `subject:` and `object:` are not references of this kind and are not
  checked: the entity population is open by design.

  **A document declaring `imports:` is exempt from all eight.** That is the
  other way a document says it does not declare its sections in full, and an
  import is carried and never followed -- resolving across one needs a second
  vocabulary in scope, which a door loading one file does not have, so a name
  this document does not declare may be one the import declares and the
  loader cannot tell that from a typo. The component that holds both
  vocabularies is where the check can be right.

- **Both resolver doors take `handles=`**, a mapping of live objects a rung is
  constructed over and a document cannot write -- an index, a store, a client.
  Forwarded into every rung's spec, so one mapping serves a composition whose
  rungs need different things and a caller holding such an object reaches rung
  construction through the published door rather than assembling a list beside
  it.

  The merge order is part of the contract: handles beat the document, because a
  document cannot write a live object; `entities` beats handles, because it is
  the door's one guarantee that every rung matches against the ontology the
  caller handed in. `build_resolver` carries the channel although this
  distribution ships no synchronous rung that needs one: the rung registry is a
  published extension point, so the rung with a synchronous form and a live
  backing is a consumer's to write, and a channel they cannot reach is one they
  reimplement.

- **`refuse_unbuildable_rungs`**, which refuses a `resolver:` composition a
  registry cannot build while constructing nothing -- an entry that is not a
  mapping, one naming no `kind:`, a kind nothing registers. Both doors run it
  before they build; it is published for the caller that opens resources on its
  way to building a cascade and needs to ask before it opens them.

- **`refuse_negative_k`**, the `k` check `declared_candidates` runs, published
  so a rung doing its own assembly refuses the same argument its siblings do.
  A negative `k` is a slice counting back from the end, so `k=-1` returns every
  entity but the last one rather than none.

- **The asynchronous rung registry declares `semantic`**, naming the install
  and the module to import, and the mark is cleared by that import. Asking for
  the kind now answers where it ships instead of reporting an unknown key and
  sending a reader to look for a typo in a name they spelled correctly.

- **`IndexItem`, `AsyncIndexSource` and three pure index sources**, in
  `dataknobs_common.index`. A thing that can stream `(id, text, metadata)`
  triples and say which named sets its ids fall in is what "some other data
  source" means to anything that indexes text, and the protocol is what keeps
  every layer above it source-agnostic. `MappingSource` indexes an in-memory
  mapping, `CallableSource` adapts any callable, and `AliasSource` is a
  decorator turning one entity into one item per surface form, all carrying the
  entity's id -- so alias matching is part of the corpus rather than a separate
  lookup table that drifts from it.

  Top level rather than inside a subpackage: the protocol has no dependency
  beyond the standard library and both a vocabulary and a bare table reach it.

  Qualification happens in the source and never in a consumer. A source emits
  ids in whatever space it was built for; nothing downstream rewrites one or
  infers a namespace.

- **`EntitySourceIndexSource`**, the adapter that makes a vocabulary
  indexable. It takes the ontology rather than its entity source, because
  producing an item needs both the set of entities to yield and a qualified id
  per item, and only one of those is on the entity source. It adds no member to
  any protocol: the enumeration is `describe().declares` and `by_type`, which
  are the same set seen from two sides, read in batches so a member called
  `stream_items` does not materialise the vocabulary.

  Three refusals, all at construction and all naming the source: a field an
  entity does not carry, a source that cannot enumerate its types at all, and a
  type the schema does not declare -- the last skipped where the document
  declares no schema section, because an empty schema section is no schema and
  refusing there would forbid the by-reference case entirely.

- **`ONTOLOGY_ID_KEY`, `TAXONOMY_ID_KEY`, `NODE_ID_KEY` and
  `ALIAS_FORMS_KEY`**, in `dataknobs_common.ontology.tags` -- the keys an
  indexed row carries to say which vocabulary, which axis, which node and which
  surface forms it is about. Published rather than spelled at each end, because
  a key spelled at each end is a reader reaching for the wrong one and a key
  nothing wrote reads as absent. The fifth key of the same row, the model that
  produced the vector, stays in `dataknobs_data.vector.content`; the two
  modules name each other.


- **`DataclassSweep`**, in `dataknobs_common.testing` -- every dataclass a
  package defines, with a value built for each from its own declared field
  types, so a guard about a *class* of types can find the class rather than the
  instances somebody thought to list. `Supplied` and `UnbuildableError` come
  with it.

  It existed as a test-directory helper here and named `dataknobs_common` in
  four places, so the second package that needed it could only get it by
  copying -- which is how a sweep acquires two spellings and then two answers.
  It takes its root as an argument now. `dataknobs-data` is the first other
  caller, and what it found on arrival is the reason: two index sources in
  exactly the shape the hashable-contract census is about, in a family whose
  three other members had already been ruled the other way in this package.
  The guard that would have caught them swept a tree they were not in.

  Its `TYPE_CHECKING` replay now seeds the module's own import context, so a
  **relative** import in such a block resolves. `exec` against a bare namespace
  has no `__package__`, so `from .vector.types import DistanceMetric` was
  skipped and the names it would have bound stayed missing -- surfacing later
  as a `NameError` from `get_type_hints` that reads as an unconstructible type
  rather than as a hole in the replay. This package writes most of these
  absolutely and barely noticed; a package that writes them relatively loses
  every one.

- **A live binding covering fewer types than the schema declares is logged at
  construction.** The undeclared-type refusal only ran one way -- a source
  declaring a type the schema does not -- and the other direction is the one
  that produces a silently partial index: a binding whose projection names one
  constant type, under a vocabulary declaring several, indexes one of them while
  a query about the others answers *not in the corpus*, which is a legitimate
  answer nothing reports as an error. A warning rather than a refusal, because
  one live table under a vocabulary naming more types is an ordinary
  configuration. **Not raised for an authored source**, which derives `declares`
  from the entities it holds, so a declared type with no members is absent from
  it -- and that is a document being explicit, not an index being partial.

- **`join_non_empty`** moves to `dataknobs_common.index`, beside the protocol it
  serves. It was written twice -- once in `dataknobs-data`'s bare-table sources
  and once in the ontology adapter's `_text_for`, one package apart, with
  different default separators -- which is the duplication its own docstring
  argued against. A pure algorithm over values; not added to any `__all__`.


- **`SyncBridgeAdapter` — the shape of a synchronous wrapper over an
  asynchronous object, declared once.** A subclass names its loop thread with
  `BRIDGE_THREAD_NAME` (required — omitting it raises `TypeError` at
  class-creation time, since the only available default is the shared name
  `run_coro_sync` already uses) and forwards through `_run(coro)`. It inherits
  `bridge=` (run on a bridge the caller owns, so several wrappers cost one
  thread), `timeout=`, `close()`, `aclose()`, both context-manager protocols,
  and a bridge built on first use rather than at construction. Override
  `_close_inner()` / `_aclose_inner()` only where the wrapper owns what it
  wraps, and reach the wrapped object from them through `_run_teardown(coro)`:
  the hooks run with the wrapper already marked closed, where `_run` refuses.
  `aclose()` guarantees the holder's *loop* is free, not that the teardown runs
  on it — a subclass whose object holds loop-bound state closes it on the
  bridge with `await asyncio.to_thread(self._close_inner)`. Teardown is
  concurrency-safe: exactly one caller of `close()` or `aclose()` tears the
  wrapped object down and the rest wait for it, so two holders closing at once
  cannot stop the loop under each other's teardown, and the bridge is asked on
  every call so a teardown that raises part way stays recoverable. The wrapped
  object is not stored by the base: it is the one thing that genuinely varies,
  and the three adopters name it differently.

- **`SyncLoopBridge.is_closed`** — whether `close()` has been claimed, for a
  teardown path that must not raise. The case it is written for is a
  finalizer, where a `RuntimeError: SyncLoopBridge is closed` has nowhere to go
  and is printed as "Exception ignored".

- **`Ontology.inherited_attributes(entity_type)` and its asynchronous twin** —
  the same walk `Taxonomy` publishes, on the object that owns the store it
  reads. It walks `entity_types` and nothing else, which is why every taxonomy
  of one vocabulary answers it identically; reaching it only through an axis
  meant building one to ask a question the axis has no part in, and choosing
  which axis to build would have been choosing something the answer does not
  depend on. Both surfaces are one line over the shared walk.

- **`EntityType.isa`** — the type this one specialises, as a declared field.
  Same shape and same reason as `RelationType.inverse_of` beside it: a scalar
  reference to another declaration in the same section, validated by the loader.

- **An entity id may be any `Hashable`, defaulting to `str`** — `EntitySource`,
  `AssertionSource`, `Entity`, `Assertion`, every `entity_id` on a resolution,
  and `Ontology`, `Taxonomy` and both cursors above them are generic in the
  entity key.

  **Existing code is unchanged.** A bare `EntitySource` is an
  `EntitySource[str]`, `load_ontology` returns an `Ontology[str]` because a
  document's ids are the strings its author typed, and every call site written
  before the parameter existed means what it meant.

  **A non-`str` key supplies a `KeyCodec`, and the type checker will not let it
  be forgotten.** The codec says how a key is written down when it leaves and
  read back when it arrives — `to_id` and `from_id`, a pair rather than a
  rendering, because `Ontology.localize` is documented as *what `entity()`
  takes* and `entity()` takes the key. `StrCodec` is the identity and what the
  `str` path uses.

  It has **no default for a non-`str` key**, and neither refused alternative
  was a matter of taste. A bound cannot express *a type that has a string
  representation*, because in Python every type has one. And `repr()` cannot
  stand in: a key is addressed by **equality** while a default `repr` is a
  function of **identity**, so two equal keys would render to two strings, one
  node would address two entities, and it would type-check and pass every test
  that holds a single key object. The field is required rather than defaulted,
  so omitting it is an error at the construction rather than a wrong answer
  later.

  Rendering happens only where an id **leaves** — `qualify` out, `localize`
  back. Everything in between carries the key, so a frozen value type never
  reaches for a codec and a key never becomes a string by accident.

  **The codec's space is the ontology's own — the whole post-ontology
  remainder**, which carries the source segment for a vocabulary binding more
  than one. That is the space `entities` is keyed by and the space `localize`
  returns, so it is the space `to_id` renders and `from_id` parses.
  `Ontology.qualify` therefore takes **the key and nothing else**: the
  `source_id` it used to take composed a segment *inside* that space, so
  `from_id` received a string `to_id` had never produced. Over `str` nothing
  showed, because the identity codec parses anything; over a key of a
  consumer's own it returned a key that addresses nothing, silently. Every id
  `qualify` builds, `localize` now reads back — unconditionally. A caller
  holding the parts separately still composes them with the free
  `qualify(ontology_id, local_id, source_id)`, which is what it is for.

  **The resolution cascade is the boundary, and it is declared rather than
  defaulted.** `MatchSignal`, `EntityResolver`, `EntityCandidate` and
  `ResolutionResult` are generic in the key; the shipped `CascadingResolver`,
  its rungs and `CascadeState` are `str`-keyed. An unparameterised generic in a
  signature binds `Any`, so a consumer's non-`str` signal would have been
  accepted and its ids would have landed in fields annotated `str` with nothing
  reporting it. `build_resolver` and `async_build_resolver` now say
  `Ontology[str]` and `EntityResolver[str]`, so a vocabulary keyed by something
  else is a type error at the call rather than a wrong answer later. Moving the
  boundary is annotations rather than transport — the rungs already read
  `by_surface_form`, which answers in the key — and is a change of its own
  size.

- **The five walk-shaped members on all four cursors** — `ancestors`,
  `descendants`, `descendants_to_depth`, `children_at_depth` and
  `paths_to_root`, on `HierarchyView`, `TaxonomyView` and both asynchronous
  twins. Each is one line over the module-level walk of the same name, so what
  each returns, which of them include their anchor and which refuse an unknown
  one are that function's contract rather than a second one. Every keyword the
  walk takes, the member takes: `cache=` on all five, `max_paths=` on
  `paths_to_root`, and `max_concurrency=` on every asynchronous twin — and each
  of those is asserted to be *forwarded*, not merely declared, because a
  signature comparison cannot tell a member that passes a keyword on from one
  that accepts it and drops it.

  **A walk is a member when its anchor means *where you are*.** That is the
  rule the set is drawn by. It puts `children_at_depth` inside — its anchor is
  required and `depth=0` is the node itself — and leaves `flatten` and `leaves`
  out, because their anchors are *optional* and default to every root, so a
  member reading the cursor's node as that argument would answer a different
  question from the one the same name answers beside it.
  `deepest_common_ancestor` is out for a plainer reason: it takes two anchors
  and a cursor names one.

  `ancestors`, `descendants`, `descendants_to_depth` and `children_at_depth`
  answer with **cursors**, so a walk composes; `paths_to_root` answers with
  **keys**, because it returns routes and a route's meaning is its order.

  **`descendants`, `descendants_to_depth` and `children_at_depth` are three
  members rather than one taking `depth=`.** The first two differ in what they
  emit — the second includes the anchor — and in what they do with an anchor the
  structure does not contain: the first answers `()`, the second raises
  `NotFoundError`. The third answers *one level* where the second answers a
  *span*, so a caller wanting it from the second subtracts two walks. One
  member would select between three contracts by the presence of a keyword.

- **`Taxonomy.inherited_attributes(type_id)` and its asynchronous twin**, and
  the fifth field they read — `entity_types`, a `Mapping[str, EntityType]`.

  A vocabulary writes `isa` twice and they are **different stores**: the
  assertions between entities, which a taxonomy's `structure` walks, and the
  `isa:` field on an entity type declaration, which carries the schema. This
  member walks the second and returns what a type may be asked for — its own
  attribute declarations first, then each ancestor's, **a nearer declaration
  shadowing a farther one of the same name**, because a subtype redeclaring
  `sku` is specialising it rather than adding a second field.

  **An undeclared type is refused; a type declared with nothing returns `[]`.**
  Those answer different questions, and collapsing them would report a caller's
  typo as a fact about their vocabulary.

  `entity_types` is a mapping rather than a source, because a vocabulary's
  instances may be millions behind a backing and its types are tens, authored
  in the document — `Ontology` already carries them that way, and
  `Ontology.taxonomy()` now hands them to the axis. It is **optional**: an axis
  built without one refuses every call to this member, which is an answer
  rather than a gap. It is **appended last**, so nothing constructing a
  `Taxonomy` positionally moves.

  **A plain `def` on the asynchronous twin**, because a mapping awaits nothing —
  the rule that already makes `AsyncTaxonomy.at()` synchronous.

- **`TaxonomyView.entity()` and its asynchronous twin** — what a node **is**,
  read off the content axis. `None` from it is a state rather than an error and
  is not what `exists()` answers: a node the structure knows with nothing
  written about it is ordinary under a live backing. `exists()` asks the
  structure; this asks the content.

- **`paths_to_root` and `deepest_common_ancestor`, in both flavours** — the
  last two walks over `Hierarchy`, each with an `async_` twin, and both
  readings of the descent the other six share.

  **`paths_to_root` answers a question `ancestors` cannot.** That walk returns
  the set of nodes above one, deduplicated, which is *what is above me*;
  this returns one tuple per route, anchor at index 0, which is *how did I get
  here*. A node with two parents gives two paths where `ancestors` gives one
  entry for each shared node above it.

  **Its cycle guard is scoped to the route rather than to the walk.**
  Reachability is a property of a route: a node on two routes is two answers,
  and a walk-scoped visited set returns one path where two exist. A path is
  emitted when it cannot be extended — at a root, or at a node whose every
  parent is already on that path — so no path here is a prefix of another, and
  **cyclic data returns paths that reach no root** rather than raising. The two
  endings look alike in the result, because the result is routes and not a
  verdict about the axis; `parents(path[-1])` is empty for a root and non-empty
  for a path that closed a cycle. Paths come back in parent order, outermost
  first. An anchor the axis does not contain is refused, because `(("x",),)` is
  exactly the shape a root gives.

  **`max_paths` bounds the one cost the ascent cannot.** The fetch is one
  request per node however branchy the axis is; the number of maximal routes up
  it doubles per stacked branch point, so a sixty-one node axis can carry a
  million. Exceeding the ceiling raises `OperationError` carrying the anchor
  and the ceiling, rather than returning the first `max_paths` routes —
  truncating would collapse *there were exactly this many ways up* into *there
  were at least this many*, which is the pair of answers `contains()` and the
  unknown-anchor refusal exist to keep apart. The ceiling is read while routes
  are emitted, so a refusal costs the ascent and not the answer it declined to
  build, and a ceiling the axis stays under changes nothing. It bounds routes
  rather than depth deliberately: an axis three levels deep whose every node
  has ten parents carries a thousand routes, and a bound on the descent would
  both miss that and end each route at a node the walk never asked about —
  which is *unknown* rather than *unextendable*. `max_paths=None` is the
  default and is unbounded, because a ceiling nobody asked for turns a correct
  answer into an exception.

  The bound refusal below one is now shared with `max_concurrency` and names
  the caller's keyword: two bounds, one rule, one message shape.

  **`deepest_common_ancestor` returns the deepest node above two others, or
  `None`** — a common ancestor with no *other* common ancestor standing below
  it. Deepest is a claim about the partial order and not about distance, and
  those agree only over a tree: one shortcut edge, a node asserted under both a
  broad category and a narrow one, puts the broad category *nearer* than a
  common ancestor standing strictly beneath it. Either argument may be the
  answer. The tie-break is **asymmetric** and is part of the definition: over a
  DAG several common ancestors can be minimal and pairwise incomparable, with
  nothing to choose between them on depth, and the answer is then the first in
  the first argument's own ancestry, nearest first — so swapping the arguments
  can swap the answer. Mutual ancestry is a tie rather than an exclusion, which
  is the only sense *deepest* has inside a cycle. Both arguments are anchors
  and an unknown one is refused, like every walk here that can emit its anchor;
  `None` means the two nodes have no common ancestor and nothing else.

- **One descent underneath every walk, keeping every edge it is told about.**
  A walk answering *what is above me* can drop the second edge into a node two
  frontiers reach, because a node reachable two ways is one member of a set. A
  walk answering *how did I get here*, or *does this ancestor stand above that
  one*, cannot: those are the questions the dropped edge is the answer to. The
  shared descent keeps the whole reply, so the readings that need the induced
  subgraph have it and the readings that do not are unaffected — over a tree
  the two coincide and the difference costs nothing.

  Repeated neighbours are collapsed there too, once, for every reading:
  `parents()` and `children()` are arbitrary consumer code and a query over a
  join answers one row per match, so a backing naming the same edge twice is
  one edge rather than two routes.

  **Every walk this package ships is now a reading of that one descent**, which
  restores three properties as structural claims rather than tallies. Each asks
  its backing about a node exactly once — `deepest_common_ancestor` seeds one
  ascent with both arguments where two composed ancestor walks re-asked the
  ancestry they shared, 44 requests over a 23-node axis where 23 answer it,
  with no cache and nothing to publish. Each asks about a
  **frontier** rather than a node, so a bulk backing gets one query per level
  and `async_drive` its round of concurrency per depth: `paths_to_root` over a
  node with eight parents is two queries rather than nine, and
  `async_paths_to_root`'s `max_concurrency` binds like every other twin's. And
  no walk keeps a memo of its own: the route enumeration reads replies already
  in hand — 16 requests for the sixteen nodes carrying thirty-two routes, where
  a route-at-a-time descent needed 125 and a memo to buy them back.

  `cache=` stays what it always was on all four new names, as on every walk
  this package ships: for spending replies across *other* walks, with no
  exception and no walk depending on one.

- **Five more walks over `Hierarchy`, in both flavours** — `descendants`,
  `descendants_to_depth`, `children_at_depth`, `flatten` and `leaves`, each
  with an `async_` twin, beside the `ancestors` pair that was there before.
  Every guarantee the existing walk makes holds for all of them: the visited
  set is unconditional, so a walk terminates on cyclic data whatever an
  acyclicity constraint claims, and results are deduplicated in walk order.
  `flatten` and `leaves` descend from every root when their anchor is omitted;
  the other three take one.

  **The anchor boundary is per walk, and it is four answers rather than one.**
  `descendants` excludes it, as `ancestors` does. `flatten` and
  `descendants_to_depth` include it — they answer *the axis from a point*
  rather than *the strict descendants of a point*. `children_at_depth` includes
  it at `depth=0`, which is the anchor alone. `leaves` includes it only if it
  is one, since a childless node is its own only leaf.

  **Every walk that includes its anchor refuses one the axis does not
  contain**, raising `NotFoundError` with the anchor in its `context`. It has
  to: a one-element result is exactly what a childless node returns, so an
  unchecked anchor comes back as a term of the axis with nothing to
  distinguish it from a real leaf — the refusal `Taxonomy.walk()` already
  made, now made by every walk with the same reason to make it. The excluding
  walks still do not refuse, because they return nothing false about an
  unknown anchor: there the answer is ambiguous rather than wrong, and
  `contains()` resolves it in one call.

  **The four flattened descents emit pre-order by discovery**: each node, then
  everything first reached through it, then the next. One rule across the
  bound, so `max_depth` decides how far a walk goes and never what order it
  comes back in — a bounded answer is the unbounded one cut short. Over a tree
  that is the depth-first order; over a DAG it is not, and the name says which
  one you get, because a node reachable by several paths is emitted under
  whichever discovered it first. `ancestors` keeps level order, because
  *nearest first* is a claim about distance that pre-order does not keep, and
  `children_at_depth` returns a level, which has no emission order to choose.
  `Taxonomy.walk()` stays breadth first: it streams, and pre-order by
  discovery is not an order a level-synchronous descent can stream. A node's
  place depends on everything under its earlier siblings, so over a root whose
  first child leads a chain the second child waits for the whole chain — a lag
  bounded by the branch's depth and by nothing else, which is a collecting walk
  with extra steps rather than a stream. Streaming it with a bounded lag means
  one request per node instead of one per level, which is the round trip the
  shared descent exists not to make.

  None of this costs a second traversal. The five share one level-synchronous
  descent with `ancestors` — one request per frontier, which is what lets the
  asynchronous driver issue one round of concurrency per depth and a bulk
  backing answer a level in one query — and differ only in how the descent's
  discovery edges are read afterwards.

  **`leaves` costs no second request either.** A node that discovered nothing
  is either a leaf or a node whose every child had already been reached along
  another path, and over a DAG those are different answers — but which one is
  in the *reply*, and the descent keeps it rather than asking again for edges
  it already had. So the walk is the descent and nothing more, and the backing
  sees each node exactly once with or without a cache.

- **`WalkCache` and `WalkCacheKey` — a cache a caller owns, for spending edge
  replies across walks.** `cache=` is a keyword on every walk here: the two
  drivers, `ancestors`, the five descending walks, both flavours of each, and
  `Taxonomy.walk()` and `Taxonomy.subtree_keys()`. It lives in the frontier
  read both drivers share, which is why the streaming walk — the one walk that
  goes through no driver at all — reaches it by forwarding a parameter rather
  than needing an implementation of its own. A cache filled by a collecting
  walk therefore answers a streaming one.

  **There is no default cache, because no walk here asks twice.** The descent
  asks each node once, and `leaves` reads childlessness off the reply rather
  than asking a second time, so a memo built per walk would fill with entries
  that walk will never read back: a 20,000-node `MappingHierarchy.snapshot()`
  held one at 107% of the edge map it returns. Lifetime is therefore the
  caller's, which is also the only place it can be decided — how stale a reply
  may be is a fact about their data, not about a walk.

  `WalkCache` is a two-member Protocol — `get` and `__setitem__` — rather than
  `MutableMapping`, so this package's own `BoundedLRUCache` fits: it implements
  every member the ABC requires without inheriting it, and an ABC matches
  nominally. `hierarchy.py` carries that as a type-checked assignment rather
  than a claim, which is how the value parameter got pinned: it has to be the
  reply type, since `get` is read covariantly and a cache of `object` does not
  satisfy the seam. A bounded cache is admitted too, and costs at most
  re-fetches — no walk's answer depends on a hit.

  A caller-supplied cache is scoped to **one axis**. The key is
  `(member, node_id)` and names no hierarchy, so a cache spent on a second axis
  answers it from the first's edges. There is no discriminator available to put
  there: a `Hierarchy` is arbitrary consumer code and need not be hashable — a
  plain `@dataclass` backing has `__hash__` of `None` — while `id()` is reused
  after a collection and would answer a new axis from a dead one's entries.

  `roots()` is deliberately not cached. One walk asks it, once, and remembering
  it would cost a caller their only chance to notice the axis grew a root.

- **`Taxonomy.subtree_keys()` and its asynchronous twin** — a root and
  everything under it, as the keys a subtree filter is built from
  (`Filter(column, Operator.IN, axis.subtree_keys(node))`). The root is
  included, the result is deduplicated in walk order, `depth` bounds it and is
  optional, and a root the axis does not contain is **refused** rather than
  returned as a one-element list a caller cannot tell from a leaf — which is
  the refusal `Taxonomy.walk()` already makes, for the same reason: both
  answers include their anchor. **The keys are the structure axis's own**, so
  the filter is right exactly when the axis and the column are keyed alike --
  a property of how the axis was bound, not of the call, which has never been
  told which table it is about to be filtered against. That is also what lets
  a key it returns go back in as a `root_id`.

- **`ScanningSignal` and `AsyncScanningSignal`, registered under
  `kind: "scan"`.** A rung that finds declared forms *inside* a query rather
  than comparing the whole of it, and reports where each one sat: every span of
  consecutive tokens is looked up as the slice it covers, longest form first.
  At most twenty-one dictionary lookups for a six-token utterance, and fewer
  unless the vocabulary declares a six-token form: the enumeration stops at
  the longest form there is, since a wider window is one no declared form
  could fill. Cutting there removes probes and no answers, and leaves a cost
  linear in the query rather than quadratic in it — for any fold that keeps
  token boundaries, which is every fold but the ones the next entry is about.
  `"my golden retriever has been limping"` comes back carrying
  `golden_retriever` at `(3, 19)` and `retriever` at `(10, 19)`, with
  `coverage.unmatched` reporting `"my"` and `"has been limping"` as the phrases
  the vocabulary does not account for.

  It overrides `DeclaredSignal._located` and nothing else, which is what that
  hook was published for: the constructor, `name`, `narrows()`, the rung-side
  narrowing, the batch loop and the `_order` hook all come from the base — the
  last of those meaning a subclass that wants its own order over two entities
  sharing one form gets it on this rung as it does on the whole-string ones.

- **`EntitySource.longest_form_tokens()` and its asynchronous twin**, answered
  by `MappingEntitySource`, `AsyncMappingEntitySource`, `Ontology` and
  `AsyncOntology`. How many tokens the longest form a vocabulary declares
  occupies — which is what lets a scan stop enumerating, since a wider window
  can match nothing. It is a member of the protocol itself rather than a
  separate optional one, unlike `AliasFormSource`: asking every source is what
  keeps the linear enumeration the common case rather than the configured one.

  **`None` where the source's own fold merges token boundaries**, and then the
  scan enumerates every window. The bound rests on a window of *L* tokens
  needing a key of *L* tokens or more, which holds for `default_normalizer`
  and fails for any fold that deletes what `token_spans` reads as a
  boundary — a vocabulary folded with one of those reaches the single key
  `goldenretriever` from `Golden Retriever`, from `gold en retriever`, and
  from a query spelling it letter by letter, so *no* finite number bounds it.
  Reporting one would be a declared form the scan silently stops finding, so
  the source reports that it cannot bound and keeps every answer at the cost
  of the linearity it never could have had.

  **A declared form whose edge is punctuation is found too.** A window starts
  and ends on a token, and is also probed widened over the punctuation
  touching it, by every prefix of that run and no further than the
  vocabulary's own forms reach (`SourceDescription.form_edge`):
  `"a (beagle), here"` finds `(beagle)` at `(2, 10)`, and `"The C.D.C. said"`
  finds `C.D.C.` at `(4, 10)`. A vocabulary with no punctuated edge reports
  `0` and is probed exactly as it would be over tokens alone. Where a window
  and its extensions reach one entity, the entity is reported once for that
  window, at the narrowest span — so a rung whose fold strips punctuation
  reports `(beagle)` as `beagle` at `(1, 7)`, not at four nested places.

  **It does not replace `ExactNormalizedSignal`, and the two compose.** A form
  no run of tokens spells — `:-)`, with no token at all, or `( beagle )`, whose
  brackets an extension cannot reach across the spaces — is reachable by the
  whole-string rung and by no scan; a form sitting inside a longer sentence is
  reachable by the scan and by no whole-string rung. A cascade wanting both
  carries both.

- **`max_edge` on `ScanningSignal` and `AsyncScanningSignal`**, forwarded by
  the `kind: scan` factory: the most punctuation characters a window is
  widened over on each side. The vocabulary's `form_edge` is the bound, and
  this caps it where nothing states one — a rung with its own `normalizer`,
  or a source reporting `None` — because the run widened over is the
  caller's text and its cost grows with its square: 90,600 extensions for one
  word between two 300-character rules. `0` is legal and extends nothing;
  below zero is refused. Like `max_window`, the one number that can cost an
  answer.

- **`max_window` on `ScanningSignal` and `AsyncScanningSignal`**, forwarded by
  the `kind: scan` factory so a document can set it. The widest probe in
  tokens, and **the only number in this rung that can cost an answer**: the
  derived bound removes probes that could not have matched, and this one
  removes probes that could. It is for the vocabulary the source cannot bound,
  where a caller who knows their own queries supplies the number the
  vocabulary could not. Below one is refused rather than clamped — a scan that
  probes nothing reports an empty result for every query, which is
  indistinguishable from a vocabulary that matches nothing. A value that is
  not a whole number — `"4"`, `2.5`, `true` — is refused with a
  `ValidationError` naming the key, here and for `max_edge` and
  `max_query_tokens`, as is a `threshold` that is not a number.

  A rung handed its own `normalizer` does not ask the source for a bound at
  all. The source measured its keys before that rung existed and cannot see
  the extra fold, so its number was never an answer to the question, and no
  source-side measurement could be.

- **The window enumeration is lazy.** Both rungs iterate the spans once and
  keep none, and the unbounded case is what makes that load-bearing: four
  thousand tokens with nothing to bound them is eight million spans, which
  cost 489 MiB to materialise and 494 KiB to stream.

- **The default composition carries the scan.** A document declaring no
  `resolver:` section builds `ExactNormalizedSignal`, then `AliasSignal`, then
  `ScanningSignal`, so a consumer who configures nothing can hand over a
  sentence and get the declared forms inside it — the offsets they sat at, and
  the phrases the vocabulary does not account for. Without it the composition a
  document gets for free compared the whole query and nothing else, which left
  `coverage.matched` empty for every resolution it could perform.

  The scan sits **last**, which decides nothing about what the cascade answers
  and one thing about what it reports. The three rungs read one index two ways
  and never disagree, so the candidates and the coverage are the same whichever
  end the scan sits at; what the position decides is the rung of *record* for a
  query the whole-string rungs already answer, and last leaves that `exact` for
  a caller whose string already *is* the phrase. Evidence is reported in rung
  order, so that moves with the position too — the same fact rather than a
  second one. A composition
  that wants the locating rung to lead writes itself out under `resolver:` —
  the composition is the policy.

- **The entity-resolution guide now carries an executed call site.**
  `docs/guides/entity-resolution.md` publishes the vocabulary it resolves
  against and the block that resolves it, and a workspace test runs that block
  as written and asserts it is character-identical to the fence — so the spans
  and coverage shown on the page are measured rather than transcribed. Its
  *Writing your own rung* section names `ScanningSignal` as the shipped
  implementation instead of walking a reader through writing one, and
  demonstrates `_located` with an override the shipped rung does not perform.

- **The vocabulary surface is on the package door.** `dataknobs_common` now
  exports the ontology family, the structural protocols and their walks, and
  the resolution cascade — 134 names, taking the package's `__all__` to 375,
  the thirty-five beyond them being the operation family, the near-spelling
  rung, the surface-form catalogue, the index-source family, the edge rule's
  three functions, `narrowest`, the tokenizer family (`Tokenizer`,
  `TOKENIZERS`, `tokenizer_from_config`), `aclosing_iter`, `PluginConfig`,
  `naming_refusals`, `fingerprint_value`, `freeze_structure`,
  `thaw_structure`, `FrozenMapping`, `ConfigFieldError`, `PluginConfigError`,
  `FactoryValueError`, `PluginUnavailableError`, `surfaced_cause`,
  `create_surfacing`, `create_surfacing_async`, `at_loop_shutdown` and
  `LoopShutdownHook`, each added by its own entry. `declared_candidates` is inside the 134 rather than beyond them,
  which is what took that figure from 133.
  Every one of them was already importable by module path; what changes is that
  they are now a promise this package keeps rather than a path that happened to
  work. Nothing is renamed and nothing shadows an existing
  export: the two sets are disjoint, checked against both the `__all__` and the
  file's own bindings, since a name published by an import line the list never
  mentions is the collision the list cannot see.

  A door publishes twice — through `__all__`, and through the module object the
  API reference renders from — so the discipline is that a construct held back
  is not imported either. `dataknobs_common.ontology`'s own door gains six
  with the same change — `AssertionHierarchy` and `AsyncAssertionHierarchy`,
  and the four taxonomy types below — taking it from 58 to 64, and `Ask`,
  `Member` and `Walk` join `dataknobs_common.hierarchy`'s.

- **`Taxonomy`, `AsyncTaxonomy`, `TaxonomyView`, `AsyncTaxonomyView`,
  `HierarchyView` and `AsyncHierarchyView` are published**, on
  `dataknobs_common` and — for the four taxonomy types — on
  `dataknobs_common.ontology` as well. Each still gains members and is
  published anyway: adding a member to a class breaks nobody, so the promise a
  door makes is one the remaining members do not put at risk, while withholding
  the name cost a consumer something real. For the taxonomy types that cost was
  an annotation — `onto.taxonomy("species")` already returns one, so the import
  only let you write its type down. For the cursors it was the capability
  itself: nothing exported returns or constructs a `HierarchyView`, so without
  the import there was no way to put one over a `Hierarchy` of your own.

- **Three constructs are on the resolution family's door and not on this
  package's.** `CascadeState`, `merge_rung` and `finish` are exported from
  `dataknobs_common.entity_resolution`, where the cascade lives, and are
  deliberately not carried up to `dataknobs_common`. They are the cascade's
  internals: a consumer adds a rung by implementing `MatchSignal` and
  registering it in `signal_backends`, both of which are exported, never by
  calling `merge_rung`.

- **A guide for the vocabulary family**, `docs/guides/ontology.md`, carrying a
  worked example end to end: a hand-written YAML vocabulary, then loading it,
  reading a surface form back to an entity, walking an axis to its root,
  reading what the vocabulary asserts, asking the source whether it can reach
  the backing a `SourceRef` names before spending one, and placing the same
  phrase with a ranked resolver. The page's
  input and its call site are executed by a workspace test that asserts both
  are character-identical to what the page publishes, so a page that goes wrong
  takes the suite with it rather than misleading a reader.

- **`dataknobs_common.hierarchy`**, the structure axis: what a node's parents
  and children are, and the walks over them. A hierarchy is read-only,
  key-addressed and **multi-parent-tolerant** — `parents(node_id)` returns a
  sequence and never a single node, because an open-world relation yields a DAG
  and a structure that silently picks one parent out of two is a lie the caller
  cannot detect.

  `Hierarchy` and `AsyncHierarchy` are `@runtime_checkable` protocols over four
  members, generic in the key with `str` **defaulted** — so a bare `Hierarchy`
  is `Hierarchy[str]` and reads as it always did, while an object tree with no
  id at all can bind the parameter to its own node type and share the same
  walks. The walks never inspect a key; they only hash one.

  `ancestors(hierarchy, node_id)` and `async_ancestors(...)` return every node
  above the anchor, nearest first, excluding it, deduplicated, and terminating
  on cyclic data — the visited set is unconditional, because data may be cyclic
  whatever an acyclicity claim says. **Both flavours are one implementation.**
  Because the asynchronous protocol returns a `Sequence` rather than an async
  iterable, a walk awaits nothing in the middle of its own logic: each is
  written once as a flavour-free generator, and only the two drivers are
  twinned. Their number does not grow when a walk is added, and the
  asynchronous one fetches a whole level per round of concurrency rather than a
  node.

  `drive(hierarchy, walk)` and `async_drive(...)` take a **fresh** walk and
  refuse a spent one. A driver learns a walk's result from the `StopIteration`
  a generator raises when it returns, so an exhausted walk raised the same
  exception carrying `None` — which would be handed back typed as the walk's
  declared result and fail somewhere else entirely. A generator that is
  suspended mid-traversal is refused too, and for a worse reason: resuming one
  would send `None` where the answer to its outstanding question belongs, so it
  would answer rather than fail.

  A walk must also *be* a generator object, and the same check pins it: the
  freshness it reads lives on the generator, so a `Walk` that satisfies
  `collections.abc.Generator` as a class is refused with `TypeError` naming the
  one-line way to keep a delegating walk — a generator function using `yield
  from`, which is a generator where a class is not.

  Where a backing offers no bulk members, that per-level concurrency is
  **bounded** by `max_concurrency`, defaulting to
  `DEFAULT_FRONTIER_CONCURRENCY`. Without a bound the fan-out is the width of
  the level, which is a property of the data rather than of anything anyone
  configured: a node with ten thousand children would issue ten thousand
  concurrent calls into whatever the backing is. The default is small and sized
  against what dataknobs ships — `dataknobs-data`'s asynchronous Postgres pool
  defaults to five connections — on the reasoning that a walk should not be the
  thing that saturates a pool it does not own. `async_drive`,
  `async_ancestors` and `AsyncTaxonomy.walk` all take the keyword — the walk
  core itself holds no configuration, so the number is threaded in rather than
  read there.

  `BulkHierarchy` and `AsyncBulkHierarchy` are **optional** protocols adding
  `parents_many` / `children_many`, for a backing that can answer a whole level
  in one query. Every walk here asks about a frontier, and `AssertionSource`
  already offered a bulk form, but the singular `children(node_id)` in between
  narrowed a frontier back to a node — so a row-backed hierarchy paid N queries
  per level with no way to say otherwise from inside the protocol. The drivers
  use the members when a backing has them and fan out when it does not, so an
  implementation with only the original four members is driven exactly as
  before. Replies are positional: one sequence per node asked about, in the
  order asked, an absent answer being an empty sequence rather than a missing
  slot. `AssertionHierarchy` implements both over `AssertionSource.find_many`.

  `EnumerableHierarchy` and `AsyncEnumerableHierarchy` are optional in the same
  way, adding `parent_edges()` — every node the axis knows and what each is
  directly under. They exist because **`roots()` is not an extent**: the four
  base members offer exactly one way to enumerate an axis, which is to start at
  the roots and descend, so a cyclic component with nothing above it is
  unreachable. That is not academic — it is what a copy of such an axis loses,
  and a copy that lost it would then refuse an anchor the live axis accepts,
  since `Taxonomy.walk` refuses an unknown anchor by asking `contains`. A
  backing holding its edges, or able to fetch them in one query, is not subject
  to the limit and this is where it says so. `MappingHierarchy`,
  `AsyncMappingHierarchy`, `AssertionHierarchy` and `AsyncAssertionHierarchy`
  all implement it; an axis behind a paged API may genuinely be unable to, which
  is why it is optional rather than a fifth member of the base protocol.

- **`MappingHierarchy` and `AsyncMappingHierarchy`**, in
  `dataknobs_common.hierarchy`: a structure axis **carried in memory** rather
  than read. They hold a node's parents as a mapping, open nothing, and are
  therefore the concrete that sits beside the protocols rather than with a
  backing package. Both implement the bulk protocols as well as the base ones,
  because one dict lookup per node is the cheapest `parents_many` there is and
  declining to offer it would be the decision needing an argument.

  Three ways in, and each answers a different question. `MappingHierarchy(
  {"beagle": ("dog",)})` carries edges you already have. **`from_nested(tree)`**
  takes the shape a person maintains by hand — a nested document with no id
  field anywhere, where a node *is* its path — and mints one id per node as a
  slug of that path, keeping the path as the name so that renaming a node
  changes what it is called and not what it is. **`snapshot(hierarchy)`** reads
  a live axis once and keeps the result: the cheap copy, ids and edges, which
  buys the one thing a live axis cannot do — say what has changed since it was
  taken — at the cost of freshness. **How complete the copy is, is a property of
  the axis**: one implementing `EnumerableHierarchy` is asked what it holds and
  copied whole, and one offering only the four base members is descended from
  its roots, so a cyclic component with no root above it is absent from that
  copy. The `max_concurrency` bound is refused before either branch, because a
  backing that answers without a frontier is exactly the one whose caller would
  otherwise have a deadlocking width silently accepted.

  **`from_nested` mints the ids an ontology mints** for the same tree under a
  `kind: nested` source. The traversal, the slug and the collision refusal are
  one implementation both doors call, so a consumer who reads a document one way
  and holds the same tree the other holds one vocabulary rather than two —
  including the refusal, since a slug collapses punctuation and case and two
  paths that reach one id are refused naming both.

  Both are frozen and **compared by identity**, which is what lets a cursor
  over either be put in a set: a mapping field cannot be hashed, so field-wise
  equality would leave `HierarchyView` promising a hash at `isinstance` and
  raising at the call. The flag is written on each twin rather than on the body
  they share, because `@dataclass` regenerates `__eq__` — and the field-wise
  `__hash__` with it — on every class it decorates.

  `contains()` answers for **every node a walk can reach** — a key of the
  mapping, or a value under any key. A node that appears only as somebody's
  parent is a term of the axis like any other, and this is not a nicety:
  `Taxonomy.walk(from_id=…)` refuses an unknown anchor by asking `contains`, so
  a backing answering on keys alone would refuse a node that is genuinely there
  and name the caller's anchor for it. `roots()` is every node with no parents,
  on the same set. The inversion behind `children()` is taken once at
  construction, because a downward walk is what makes an inversion-per-call
  quadratic.

  The asynchronous twin awaits nothing, and that is the point rather than an
  oversight: a consumer typed against `AsyncHierarchy` — because the rest of
  their vocabulary is by-reference — still needs something hand-built to put in
  the slot. Its `from_nested` is a plain `def` for the same reason, since a tree
  held in memory has nothing to await; its `snapshot` is `async`, because that
  one really does read the axis, and takes `max_concurrency` like every other
  asynchronous entry point here.

- **`dataknobs_common.ontology.taxonomy`**, one relation of a vocabulary
  reified as a walkable axis. `Taxonomy` and `AsyncTaxonomy` hold a definition
  and three backings — structure, content, and the assertions the edges were
  made of — and no copy of any of them, so a rebuild beneath one is visible on
  the next read. The module sits beside the assertion backing rather than
  beside the protocols it holds: its cursor needs the ontology model at
  runtime, and a concrete goes where its dependency is. `walk()` yields every node at or under an anchor, breadth first, each
  one once, bounded by `max_depth`. It streams, so it does not go through the
  collecting walk core — but it shares the step that reads a frontier, so both
  flavours get whatever the drivers get: one bulk query where the backing
  offers one, one bounded round of concurrency per level where it does not.

  A `from_id` the structure axis does not contain is **refused**, naming the
  anchor and the axis. The anchor is included in the output by design, so
  seeding a walk with it unchecked would emit an id the axis does not contain
  as though it were a term of the axis, and the caller could not tell — a walk
  is exactly what they asked for. Yielding nothing would be worse still: it
  collapses *nothing below this node* into *this node is not here*, the two
  answers `Hierarchy.contains` exists to keep apart. This is the walk that asks
  it.

  Both types pin the node key to `str`. The hierarchy protocols are generic
  because the walks only hash a key, but a taxonomy carries the *content* axis
  as well, and that is an `EntitySource` addressed by `str` because an `Entity`
  has a `str` id — so a generic structure axis here would permit an
  integer-keyed hierarchy beside an entity lookup that cannot be asked about an
  integer. The pin is spelled `Hierarchy[str]` rather than left bare so that it
  reads as the boundary it is.

- **`Ontology.taxonomy(name)`** and its asynchronous twin, building that axis
  from three fields the ontology already holds and **no consumer input** — the
  structure is its own assertions read for one relation, the content is its
  entity source, and the assertions travel along so a cursor over the axis can
  later report the edge it walked rather than only its endpoints. It is a plain
  `def` on the asynchronous twin, which constructs and awaits nothing.

  Both axes default to the live read, and the two `materialized` modes are
  answered differently. **`materialization.structure: materialized` is
  honoured** — the loader doors take the copy, once, at load, and `taxonomy()`
  hands it back in the `structure` slot. That location is forced rather than
  chosen: `taxonomy()` is a plain `def` on both flavours, so there is nowhere in
  it to await the asynchronous snapshot, and it builds afresh on every call, so
  a copy taken there would be a new copy with a new build time on every fetch.
  The copied axis is the *whole* axis rather than the part a descent reaches,
  because `AssertionHierarchy` can enumerate its edges — so a mutual `isa`
  survives being materialized.

  **`materialization.content: materialized` is refused, naming the axis** — it
  is a copy of every entity on the axis and needs a store to hold it, and a
  vocabulary loaded from a file binds none. So is a definition declaring
  `structure: materialized` on an `Ontology` built directly rather than by a
  door, which carries no copies: pass the axis in `structures={…}` or declare
  `on_demand`, because substituting the live read would hand back a different
  object under the name the config used. Either refusal fires where the caller
  asked for the axis rather than at the first walk, which is a call site with no
  idea why it failed.

  `Ontology` and `AsyncOntology` therefore carry a further field, `structures` —
  the copied axes keyed as `taxonomies` is — by the name a definition is filed
  under, not by `definition.id` — and empty for a vocabulary that declares no
  `materialized` structure, which is every vocabulary that says nothing.

  `AssertionHierarchy` and `AsyncAssertionHierarchy`, in
  `dataknobs_common.ontology.hierarchy`, are what answer the structure axis
  over a vocabulary: `parents(x)` is `find(subject=x, …)` read for its objects
  and `children(x)` the mirrored query, with nothing cached. **An axis is made
  of asserted edges**, so an edge the document states as `polarity: negated` is
  not walked — it is absent from `parents`, `children` and both bulk forms, the
  node it would have placed is reported as a root, `contains` answers `False`
  for a node named only by negated edges, and a snapshot does not hold it. That
  decision has one home, **`edge_criteria(relation)`** beside them — *this
  relation, asserted*, as criteria to unpack into either `find` — which every
  read of both flavours goes through rather than restating at each of its eight
  call sites, and which the taxonomy cursor and a consumer reading an axis's
  edges straight from the source can unpack too. Criteria rather than a read,
  so it has no flavour and is written once. They live beside the ontology rather than beside the protocol they
  satisfy, because they are made of ontology types — the same rule that puts a
  database-backed hierarchy in `dataknobs-data`.

- **The anchored view** — `Taxonomy.at(node_id)` and its twin return a cursor
  over the axis: `TaxonomyView` and `AsyncTaxonomyView` in
  `dataknobs_common.ontology.taxonomy`, and `HierarchyView` /
  `AsyncHierarchyView` in `dataknobs_common.hierarchy` for a bare structure
  with no vocabulary behind it, generic in the key the way the protocol is.
  Six questions from one node — `exists`, `is_root`, `is_leaf`, `parents`,
  `children` and `at` to re-anchor — and, on the taxonomy cursor, two more:
  `parent_edges()` and `child_edges()` return the neighbour cursor **and the
  `Assertion`** that put it there, one pair per assertion, so one call gives
  both the annotation and a position to keep walking from. The cursor holds
  the structure rather than a copy, owns nothing, and two views over one axis
  are equal exactly when they name the same node. Cursors **hash — over every
  backing this package ships**, so a walk a consumer writes can key its
  visited set on them rather than on bare ids. Reaching
  that meant comparing the thing a cursor holds by identity, on both halves:
  `Taxonomy` and `AsyncTaxonomy` are frozen and identity-compared, and so are
  `MappingHierarchy` and `AsyncMappingHierarchy`, because field-wise equality
  generates a `__hash__` that reaches `definition.metadata` on the one and
  `parent_map` on the other — dicts, unhashable however frozen their owner is
  — and a cursor that satisfies `isinstance(view, Hashable)` and then raises
  at the call is worse than one that never claimed to. **A structural cursor
  hashes exactly as far as what it holds does** — the capability is reported,
  not required, and the field tuple is the structure *and* the key. That is the
  thing to know when either is your own: a frozen dataclass over a `dict` puts
  the shape back from either side, `eq=False` takes it out again, and the
  `Hashable` bound on the key parameter does not catch it, since such a type
  satisfies the bound and raises. On the mapping twins that identity is
  *forced*, not chosen: they hold the mapping you passed, so a value-derived
  hash would move when you mutate it, in the set the hash exists to serve.
  `AssertionHierarchy` and `AsyncAssertionHierarchy` reach the same place by
  the other route — they hold a handle and a **name**, so they now
  canonicalise it (`relation_id`) at construction, and compare by the identity
  of the source and the value of the relation. Naming a relation by its
  `RelationType` rather than its id therefore builds the same axis, where it
  used to build one that read alike, compared unequal, and withheld the hash.
  The cost is that two
  *separately built* axes over one ontology no longer compare equal, and
  neither do two mappings holding the same edges; `Ontology.taxonomy()` builds
  on each call, so hold the axis you walk from, and ask `parent_edges()` when
  the question is whether two mappings carry the same edges.

  **A node that is not here is neither a root nor a leaf.** `is_root()` and
  `is_leaf()` are `False` wherever `exists()` is `False`, because an absent
  node has an empty `children()` too and a consumer deciding whether a
  placement is specific enough to act on would otherwise read *not here* as
  *fully specified* — on a public vocabulary whose `isa` axis named 92 of 170
  terms, that was 46% of it. The door does not check containment, on either
  flavour: the view answers `exists()` for itself, and checking on the
  asynchronous twin would drag a plain accessor into the loop. `walk()` still
  refuses an unknown anchor, because a walk includes it.

  `()` from the edge members means *nothing is written on any edge here* —
  true of a root, an absent node, a parent nothing annotates, and a taxonomy
  whose `assertions` is `None`, which `taxonomy.assertions is None` tells
  apart. A stated negation is never a pair: the edge read narrows through
  `edge_criteria` the way the structure does, so a document stating both
  polarities on one edge hands back the asserted one. Every structural member
  of the taxonomy cursor forwards to the hierarchy cursor and re-walks nothing,
  and a test patches each forward to keep it so. `at()` is a plain `def` on
  every twin. The three walks and `entity()` are declared and arrive later; the
  [anchored view guide](https://kbs-labs.github.io/dataknobs/packages/common/anchored-view/)
  has the worked cursor.

- **`object_entity_id(term)`** in `dataknobs_common.ontology.sources`, beside
  `relation_id`: the entity an assertion's object points at, or `None` for a
  literal. Public because two readers now ask it, and a second copy of *what
  counts as an entity object* is a rule that can disagree with itself.

- Everything in the three modules above is imported **by module path**. None of
  it is re-exported from `dataknobs_common` or `dataknobs_common.ontology` yet
  — including `object_entity_id`, which is public in its own module while
  `relation_id` beside it is also on the package door. A name on a door is a
  name consumers hold, and what holds each of these back is not one reason:
  most are settled and waiting only on the release that opens the door —
  `MappingHierarchy` and `AsyncMappingHierarchy` among them — while
  `drive` / `async_drive` are complete but under an open proposal to widen the
  core they take, and the two taxonomy types and the four cursors are still
  gaining members. The
  [hierarchies and taxonomies guide](https://kbs-labs.github.io/dataknobs/packages/common/hierarchy/)
  gives the import lines, which name is in which group, and a worked axis.

- **`dataknobs_common.ontology`**, a vocabulary of entities, the relations
  between them, and the axes they form. An ontology here is a **value**: it
  holds sources rather than entities, owns no lifecycle, and its accessors are
  pure over its own fields, so it is safe to hold, share and pass without
  anyone having to remember to close it.

  Two doors load one. `load_ontology(path)` needs no database, no embedder and
  no event loop — a file a person edited is already a list once read, and the
  call is not `async`. `async_load_ontology(path)` returns the same vocabulary
  with asynchronous sources, reading through `asyncio.to_thread` so the parse
  never runs on the caller's loop. Neither forwards to the other; they meet at
  `build_ontology(config)`, which validates and maps and binds nothing.

  Both refuse a *live* source kind, naming the source, its kind, and what to
  use instead. The refusal is about **ownership** rather than about what is
  installed: binding a database source creates something that must be closed,
  and a module-level function has no `close()`. So one config means one thing
  in every environment.

  The module ships `Entity`, `EntityType`, `RelationType`, `Assertion`,
  `AttributeDef`, `Literal`, `EntityRef`, `SourceRef`, `Provenance` and
  `TaxonomyDefinition`; `qualify()` / `split_qualified()` for namespaced ids;
  four source protocols with sync and async twins; and four in-memory
  concretes over an authored file. A hand-maintained nested tree with no `id`
  anywhere gets one minted per node from its path, with the path kept as the
  name — so renaming a node changes what it is called and not what it is.

  **A vocabulary can state a negation.** `Polarity` has two members, an
  assertion carries one defaulting to `ASSERTED`, and `find` / `find_many` on
  both `AssertionSource` twins take `polarity=` to select on it — omitted, it
  does not constrain, so a caller asking what the vocabulary says about a
  subject gets the negation too. The parameter is on the protocol from the
  first release deliberately: these are `@runtime_checkable` protocols a
  consumer satisfies structurally, and adding a keyword later leaves
  `isinstance` passing while every call carrying it raises `TypeError` against
  their implementation. The matching happens once, in the index both mapping
  concretes forward to, so the two flavours cannot disagree about it.

  **A key only a later version reads is refused rather than dropped** —
  `condition:` on an assertion, and `cardinality:` / `condition:` /
  `constraints:` on a relation type — naming the key, the row and the version
  that has it. Silently discarding them made *deferred* and *honoured*
  indistinguishable from the author's chair: a relation type declaring
  `cardinality: many_to_many` reported no error and constrained nothing. An
  unknown `polarity:` is refused the way an unknown `inference:` already was,
  through one reader every authored enum now goes through, so the refusal is
  a `ValidationError` a caller holding either door's documented contract
  actually catches.

  **`imports:` survives the load**, as `tuple[str, ...]` on `OntologyParts` and
  both ontology flavours. It is carried and never followed: resolving a
  reference across an import needs a second vocabulary in scope, which a door
  loading one file does not have — but dropping the list left the component
  that *does* have one unable to see what to resolve against.

  **`qualify()` and `localize()`** are members on both flavours, because they
  know the ontology's own id. `qualify` composes the free function rather than
  spelling a namespaced id a second way; `localize` returns an id in this
  ontology's space — the bare local id for a single-source vocabulary, the
  source segment kept for a multi-source one, since that is the space
  `entities` speaks — and **refuses an id belonging to another ontology,
  naming both**, which is the one thing the free `split_qualified()` cannot do
  because it does not know whose ids it is parsing.

- **`Capability.ORIGIN_FETCH`**, declaring that a source can reach the backing
  record an entity's `SourceRef` points at. Its absence is how an authored
  vocabulary states that `fetch_origin` will answer `None` for every reference
  it is handed — which a caller cannot otherwise tell apart from "no such
  row". The `SourceRef` still travels out intact, so a consumer can spend it
  on their own data even where we cannot.

- **`Record`, `Field` and `FieldType` are `dataknobs-common`'s**, in the new
  `dataknobs_common.records` and `dataknobs_common.fields` modules and exported
  at package level. They are pure data — a typed value, a named collection of
  them, and an enum — with no transport, no connection and no third-party
  import, so they were the one part of the record model `dataknobs-common`
  could take on without adding a dependency. `dataknobs-data` re-exports all
  three from both `dataknobs_data` and `dataknobs_data.records` /
  `dataknobs_data.fields`, so every existing import keeps resolving to the same
  object.

  `VectorField` stays in `dataknobs_data.fields`: it needs `numpy` at runtime,
  and `dataknobs-common`'s only declared dependency is a marker-scoped typing
  backport.

- **`field_type_backends`**, a registry of `Field` subclasses keyed by
  `FieldType` value, with `register_field_class()` to add one.
  `Field.from_dict` consults it to decide which class to build. The dispatch it
  replaces was a hardcoded pair of enum members inside the base class, which no
  consumer could extend and which pointed `dataknobs-common` at a class that
  cannot live there. `dataknobs_data.fields` registers `VectorField` for
  `VECTOR` and `SPARSE_VECTOR` on import; a type with no registered class
  builds the class `from_dict` was called on.

- **`assert_twins_agree` and `assert_twin_types_agree`** in
  `dataknobs_common.testing`, a drift guard for a synchronous callable and its
  asynchronous twin. A twinned API is two callables a caller is invited to treat
  as one, and that invitation is honest only while the pair agrees — a keyword
  added to one half and forgotten on the other fails nothing at the time, and
  surfaces later as flavour-agnostic code that is wrong against whichever half
  its author did not reach for. A different axis from the factory-parity
  helpers next door, which compare a config surface to a constructor.

  Each difference is **declared and compared by equality**: `async_only` for a
  parameter only the asynchronous half takes, `flavour_typed` for one whose
  annotation differs because the parameter is itself flavoured, `compare_return`
  for whether the return annotations are contract or flavour. The other guards
  in this package take suppression lists and must separately check that every
  entry still matches something; equality gives that for free, so a declaration
  naming a parameter since adopted, renamed or removed fails the assertion
  rather than going quiet. Naming a difference is also what makes a *second* one
  fail rather than join the first, which a tolerance of "at most one" would not.

  An async generator counts as the asynchronous half.
  `inspect.iscoroutinefunction` is the obvious flavour check and the wrong one —
  an `async def` containing a `yield` is an async *generator*, for which it
  answers False, so a streaming twin would read as synchronous and the check
  would fail on the pair whose halves differ most.

- **`dataknobs_common.entity_resolution`**, the placement family: turning a
  string into ranked entities, with the reason each one won. It lives in the
  dependency-free package and imports nothing from `dataknobs_common.ontology`
  and nothing from `dataknobs-data`, so building a rung over a vocabulary
  someone typed costs no database, no embedder and no event loop.

  `MatchSignal` and `AsyncMatchSignal` are one rung of a cascade;
  `EntityResolver` and `AsyncEntityResolver` are the cascade. `DeclaredSignal`
  and `AsyncDeclaredSignal` are the base to subclass — set `key`, implement
  `_hits`, and the constructor, `name`, `narrows()`, the batch loop and the
  rung-side narrowing come with it, the last of them *correct*: it is a
  superset filter, which is the one direction a rung may be wrong in, because
  the cascade rules on everything a rung produces and can only remove.
  `ExactNormalizedSignal` and `AliasSignal` ship over an authored vocabulary,
  in both flavours.

  `CascadingResolver` asks its rungs in order until `k` is filled. Position is
  fixed by the first rung that produced an id and by nothing later; a rung
  seeing an id again appends its evidence and moves nothing; every candidate
  carries the evidence of every rung that proposed it, so `explain(entity_id)`
  answers *why did this win* without re-running the query. A candidate is
  carried through rather than rebuilt, so a score a rung set itself survives
  the cascade, as does an `EntityCandidate` subclass's own type and fields.

  `within` scopes a resolution: a set id, a collection of them, or a mapping
  from scope axis to either — `AND`-ed across axes, unioned within one. The
  **cascade** decides it, against the entity source it holds, so two rungs with
  different backings cannot disagree about what an entity is. A rung declares
  through `narrows()` whether it can honour a filter and is offered one only if
  it can. An axis a source does not publish is **refused** rather than answered
  with nothing, because an empty result is what a correctly spelled scope over
  a vocabulary holding none of that type returns too. `MembershipOracle` is how
  a source that knows more than a type about its entities publishes further
  axes — `memberships()` says what one entity is, `axes()` says which names may
  be asked.

  A rung need not share the cascade's backing, so it can answer with an id that
  backing does not carry — a stale index, which is an operational fact rather
  than a bug. Such a candidate is **dropped**, since nothing can show it is
  inside the scope, and **named** in `Coverage.beyond_authority`, so *narrowed
  to nothing* and *could not be checked* stop being one answer. That field
  holds entity ids rather than query text, accumulates across a resolution's
  rungs without duplicates, and is empty wherever nothing was scoped: an
  unscoped resolution asks the authority nothing, and reporting a check that
  was never made is the claim the field exists to refuse. An unknown *axis* is
  refused rather than reported because it has no innocent reading; an unknown
  *id* has one, and refusing would fail every scoped query until somebody
  rebuilt an index.

  `signal_backends` and `async_signal_backends` look a rung up by the name a
  consumer writes as `kind:`. Two registries rather than one, because a
  runtime-checkable protocol compares member *names* and both flavours spell it
  `candidates`, so a single guard could not tell the twins apart. A
  wrong-flavour registration is refused at registration for a class factory and
  at `create()` for a callable one — never at the caller's `await`. A rung that
  exists in one flavour only is *declared* in the other with a reason, which
  `PluginRegistry.unavailable_reason(key)` reads, so asking for it says why
  rather than "unknown key". Registering a conforming rung clears the mark.

  `build_resolver` and `async_build_resolver` build the cascade a document
  configures. A second function rather than something `load_ontology` returns,
  because an `Ontology` is a value with no lifecycle and nowhere to put a
  runtime. Silence builds the declared order; an empty `rungs:` list builds a
  cascade that matches nothing, and the two are deliberately different. The
  build door refuses a rung kind it cannot build, naming the kind and the door
  that can; the loaders refuse nothing on a resolver's behalf, since a caller
  reading a vocabulary for its entity types builds no cascade.

- **`AliasFormSource` and `AsyncAliasFormSource`**, an optional protocol
  carrying `by_alias_form`. Reporting which entities declare a form as an
  *alias* specifically is a capability a source may or may not have, and it is
  separate from `EntitySource` because that protocol is `@runtime_checkable`
  and consumers satisfy it structurally: a member added there turns every
  implementation we never see from conforming into non-conforming at once. A
  source without it yields an `AliasSignal` that matches nothing, which is what
  *this vocabulary declares no aliases* means.

- **Every value type in the ontology and resolution families answers
  `Hashable` honestly.** A `@dataclass(frozen=True)` with equality left on gets
  a generated `__hash__` over its field tuple, so the *type* satisfies
  `collections.abc.Hashable` whatever the fields hold — give it a mapping and
  the check answers `True` while the call raises. A type that passes the check
  and fails at the call is worse than one that never claimed the capability,
  because the check is how a caller is supposed to ask.

  So each of these picks one of the two honest answers, and which one is a
  property of what the value is for. `Ontology`, `AsyncOntology` and
  `OntologyParts` are **compared by identity**: they are built values holding
  sources, nothing compares two of them, and two loads of one document are two
  vocabularies. `SourceRef`, `Provenance`, `Literal`, `ProjectionContext`,
  `SourceDescription`, `ResolutionRef` and `OntologyConfig` are **compared
  field-wise and are unhashable**: two of each really can be equal, and for
  several the equality is load-bearing — `ProjectionContext` canonicalises its
  relation *so that* two contexts naming one relation compare equal,
  `describe()` builds a fresh `SourceDescription` per call, and every
  `StructuredConfig` subclass inherits `from_dict(to_dict()) == cfg` as a
  declared property.

  What this means at a call site: `hash(onto)` works and `onto == onto2` is
  identity, while `hash(ref)` raises `TypeError` and `ref == ref2` compares the
  fields. `isinstance(value, Hashable)` now answers correctly for all ten, so a
  caller guarding with it is guarded.

- **The default scope axis is `ENTITY_TYPE_KEY`, and it is named for the values
  it holds.** `within="Breed"` and `within={ENTITY_TYPE_KEY: "Breed"}` are one
  scope, as they always were; what the axis is called now says what belongs in
  it. The projection behind it answers with `Entity.type`, and the same package
  keys `Ontology.taxonomies` by `TaxonomyDefinition.id` — two id spaces that
  are easy to confuse and produce different results. `refuse_unknown_axes`
  refuses an axis a source will not answer for, but it cannot see a value from
  the wrong id space under an axis it *will*; naming the axis for its contents
  is what puts that mistake back inside the refusal's reach.

- **`within_memberships`, `within_axis_names` and `refuse_unknown_axes` declare
  what they take.** Their `entity` and `source` parameters were `Any` with the
  contract written in prose beside them. `entity` is an `Entity`; `source` is
  **`ScopeAuthority`**, published alongside them — an entity source of either
  flavour, optionally a `MembershipOracle`, or nothing. The oracle arm is part
  of the type rather than a note about it: an ordinary `EntitySource` declares
  no `memberships`, so a union without it lets a type checker prove the oracle
  branch unreachable. All three names are importable from
  `dataknobs_common.entity_resolution`.

- **`edge_criteria` and `EdgeCriteria` are on the `dataknobs_common.ontology`
  door.** The function builds the criteria an asserted edge is read under, and
  a consumer building an axis over `onto.assertions.find(relation="isa")`
  reaches the same narrowing by unpacking them. Its return type travels with
  it, because a published function whose result type is not published leaves a
  caller unable to annotate what they were handed.

- **A rung can say where in the query a form sat.** `DeclaredSignal` and
  `AsyncDeclaredSignal` publish `_located`, which answers with `FormHit`s — an
  entity id and a half-open span — so a rung that *locates* declared forms
  inside an utterance is written by overriding one method. `_hits` stays for a
  rung that compares the whole query and the base class locates what it
  returns, so both kinds of rung produce spans and the slot-filling caller who
  already knows the phrase takes the same path as the one who hands over a
  sentence. `_order` is the third hook: a declared hit scores `1.0` by fiat and
  carries no order, so an order that is to mean anything — the longer form
  before the one it contains — has to be published by the rung.

- **`content_span` and `token_spans`** in `dataknobs_common.text`, re-exported
  on the package door and the resolution family's. The first is the extent a
  fold keeps, which is what a whole-string match reports rather than
  `(0, len(query))`. The second is the token-boundary policy: where the words
  are, which is what stops a scan finding `beagle` inside `unbeagleable`, and
  what an n-gram probe enumerates — 21 dictionary lookups for a six-token
  utterance. They are separate from `default_normalizer` because folding and
  bounding are different questions, and the fold that serves a whole-string
  lookup does not serve a scan unchanged.

- **The edge rule, beside `token_spans` in `dataknobs_common.text`:
  `punctuation_edges`, `edge_extensions` and `probe_spans`**, re-exported on
  the same two doors. A token boundary alone never reaches a form that starts
  or ends on punctuation, so the rule's second half widens a span over the
  punctuation beside it — characters neither alphanumeric nor whitespace, by
  every prefix of the run, so an extension never crosses a word or a space.
  `punctuation_edges(form)` measures how far a form's own punctuation reaches
  (`"(beagle)"` is `(1, 1)`); `edge_extensions(text, span, limit)` is one
  span's extensions, widest first; and
  `probe_spans(text, longest, edge=0, tokens=None)` is the whole enumeration a
  scan runs, windows longest first and each preceded by its extensions. It
  looks nothing up, so a synchronous scan, an asynchronous one and a
  consumer's own each drive it with their own lookup. `tokens` takes the
  caller's own tokens — in order, not overlapping, touching allowed, refused
  with `ValueError` naming the bad one — so a vocabulary of symbols, grouped
  numbers or an unspaced script is enumerated over units that reach it; `None`
  is `token_spans(text)`.

- **`narrowest(text, hits, *, span, key)`, in `dataknobs_common.text`** and on
  the same two doors: one hit per key per window, the narrowest span that
  reached it, in the order the hits arrived. An extension and a fold that
  strips punctuation make one entity reachable at several nested spans, and
  this keeps the one where the punctuation took no part. Hits are grouped by
  the span left after trimming every non-alphanumeric character, whitespace
  included, so it is exact over a caller's tokens as well as the default ones;
  a hit with no alphanumeric character keeps the empty core at its start and
  stays apart from its neighbours. Generic over the hit type: `ScanningSignal`
  calls it over `FormHit`s, and a second scanner over `probe_spans` calls it
  over its own. A hit whose span is not inside the text (`0 <= start <= end <=
  len(text)`) is refused with `ValueError` naming the hit, as `probe_spans`
  refuses a caller's token.

- **A tokenizer for the scanning rungs: `tokenizer=` on `ScanningSignal`,
  `LexicalSignal` and their async twins, with `Tokenizer`, `TOKENIZERS` and
  `tokenizer_from_config`** in `dataknobs_common.text` and on both doors. A
  tokenizer is any callable returning a string's tokens as spans; the rung's
  windows start and end on its tokens. A document names one under
  `tokenizer:` on a `kind: scan` or `kind: lexical` rung — a name in
  `TOKENIZERS`, or `{name: ..., <params>}` — and an unknown name is refused
  with `ValidationError` listing the registered ones, at the document doors;
  through `signal_backends.create` it arrives as the `OperationError` wrapping
  it. `default` is registered
  and is `token_spans` itself. A scan with any other tokenizer does not take
  its window or edge bound from the source, whose counts are in default
  tokens, so `max_window` and `max_edge` are its only caps — as for a rung with
  its own `normalizer`. `LexicalSignal`'s bound is in characters and is
  unchanged by a tokenizer; its `max_query_tokens` counts the tokenizer's
  tokens. The async twins call any tokenizer except `token_spans` off the
  event loop, through `asyncio.to_thread`, because a tokenizer may load a
  dictionary or call a service — so a tokenizer must be thread-safe, since
  concurrent queries call one instance from several threads. Both lexical rungs
  count a query's tokens before they read the catalogue.

- **`ScanningSignal.window_bounded(spec, longest_form_tokens)`** and its async
  twin's: whether a rung built from a configuration spec bounds its window
  over a source reporting that count — the rung's own rule, asked before it is
  built. `declared_signal_metadata` publishes it as `window_bounded` in a
  rung's registry metadata when the class defines it, so a door refusing an
  unbounded scan asks the rung rather than restating which keys bound it. A
  consumer's rung declaring `bounded_by_longest_form` opts in by defining the
  same classmethod on its own class: the answer is not inherited, because a
  subclass's factory may read the spec differently, so a subclass that wants
  to be asked defines it and delegates to `super()`. One that does not, or that
  sets the name to `None`, is published as `False`, and a door reads it as
  unbounded.
  `ScanningSignal.edge_bounded(spec, form_edge)` is the same question about
  the second bound, how far a probe widens over punctuation, published as
  `edge_bounded` on the same terms beside a third class fact,
  `bounded_by_form_edge` (true on the two scan twins only). Each answer reads
  its cap first (`max_window`, `max_edge`), so a capped spec builds no
  tokenizer to answer.

- **`SourceDescription.form_edge: int | None`, with no default**, for the
  reason `declares` has none. How many punctuation characters the widest edge
  of a declared form carries: `0` for none — a scan extends nothing — `n` for
  at most `n` on each side, and `None` for *cannot say*, which a scan answers
  by extending over the whole run: the same answers for more lookups.
  `MappingEntitySource` and its async twin measure it over their forms as
  written and as folded — the punctuation an extension reaches is in the
  query, spelled as the form was written, so a fold that spells `#` out still
  reports `1` for `C#` — and report `None` where the fold merges tokens. A field on the description rather than a protocol member
  beside `longest_form_tokens()`, because `EntitySource` is
  `@runtime_checkable` and a new member would stop every structural conformer
  from conforming.

- **`ResolutionResult.matched_text()` and `.unmatched_text()`**, which slice
  `Coverage`'s spans back out of `query`.

- **`assert_twins_agree` can check a member that is synchronous on both
  halves.** A twinned type has them — a name property, a predicate, an ordering
  hook over data that has already arrived — and they reach for nothing, so
  making the asynchronous half a coroutine would cost every caller an `await`
  for no I/O. Such a pair failed the flavour assertion outright, so the only way
  to keep the guard green was to leave the member out of the list, where nothing
  checked it. Declare it instead: `unflavoured` on `assert_twins_agree`, or
  `unflavoured_members` on `assert_twin_types_agree`, which names *members*
  rather than parameters and so carries an explicit subset check where the other
  declarations self-check by equality. The flavour assertion relaxes and nothing
  else does — parameter names, defaults, kinds and annotations are still
  compared, and a member that later becomes genuinely asynchronous fails rather
  than going quiet.

### Changed

- **Importing `dataknobs_common` no longer loads its test helpers.** The
  package publishes 18 names from `dataknobs_common.testing`, such as
  `requires_ollama` and `get_test_bot_config`, and imported them eagerly. Where
  `pytest` was installed, that built skip markers which tried to reach Ollama,
  Redis, Postgres, Elasticsearch and LocalStack on every import of the package.
  The names, and `dataknobs_common.testing` itself, are now loaded when first
  used, and are still imported from the package as before.

- **`make_localstack_s3_bucket` ensures each bucket once per session.** It is
  now session-scoped and remembers the buckets it has made, so a later test
  asking for the same bucket makes no request. Each ask used to cost about
  40 ms against a warm LocalStack: a new event loop, an `aioboto3` session and
  a `HEAD`. A bucket whose ensure raised is not remembered. A test that deletes
  a bucket should use a name no other test asks for, since the session will
  not recreate it.

- **`PluginRegistry.get` and `get_async` refuse a key declared unavailable,
  even with a `default_factory`.** They reported such a key as `"Plugin
  '<key>' not registered and no default available"`, and on a registry with
  a `default_factory` built the default in its place -- a different plugin
  from the one named, while `create` refused it. They now raise
  `PluginUnavailableError` with the declared reason, as `create` does, before
  the default is tried. It is a `NotFoundError`, so an existing `except
  NotFoundError` keeps catching it; a caller that relied on the default
  standing in for an unavailable key now gets the refusal. An unknown key
  still gets the default, and its message is unchanged.

- **`sanitize_for_json` and `validate_json_safe` take only their documented
  parameters.** `sanitize_for_json` also accepted `_path` and `_dropped`,
  and `validate_json_safe` accepted `_path`, all marked internal. Passing
  `_dropped` turned `on_drop="error"` off: the call returned without
  raising. Both are removed; passing either is now a `TypeError`. A caller
  that passed `_path` to prefix its diagnostics prefixes the reported paths
  itself.

- **BREAKING: a mapping that does not fit its `StructuredConfig` raises
  `ConfigFieldError`.** `from_dict` used to pass a mapping missing a required
  field straight to the dataclass constructor, which raised CPython's
  `TypeError` and named only the first field. It now refuses the mapping
  first, naming the class and every missing field. The unknown-key refusal
  under `_UNKNOWN_KEYS = "raise"` raises the same type, with its message
  unchanged, and so does `from_components()` with no `config` on a class with
  required fields. A missing field in a nested section names the nested class.

  `ConfigFieldError` (in `dataknobs_common.exceptions`, exported from
  `dataknobs_common`) is both a `ValidationError` and a `ValueError`. Every
  `except ValueError` around `from_dict` still catches it, and a door that
  documents `ValidationError` meets that contract with no translation. Its
  message names only the class, its fields and the keys the caller wrote,
  never a value, and its `context` carries `config_class` with `missing` or
  `unknown` and `accepted`. Built through a `PluginRegistry`, the refusal
  reaches the caller as a `PluginConfigError` carrying the same message and
  `context` (see the `PluginRegistry` entry under Fixed). A required field
  written `None` is still supplied, not missing. On a class with
  `_UNKNOWN_KEYS = "raise"`, a key that is not a string (YAML's reading of an unquoted `yes:`, `on:` or `null:`) raises the
  same type, naming the key, instead of a `TypeError` from sorting the keys.

  - **Migration:** a caller that catches `TypeError` around `from_dict`,
    `from_config`, `from_config_async` or `from_components` to detect a
    missing field catches `ConfigFieldError` instead, and reads
    `e.context["missing"]` rather than parsing the message. A caller that
    catches `ValueError` there now catches a missing field as well as an
    unknown key. A subclass that gives a declared field a default in a
    hand-written `__init__` is refused for that field before the `__init__`
    runs; declare the default on the field.

- **BREAKING: a `StructuredConfig` is no longer hashable.** Every subclass
  compares field by field, which the round-trip property
  `from_dict(to_dict()) == cfg` depends on, and was given a hash over its
  fields as well, because it is a frozen dataclass with equality on. So
  `isinstance(cfg, collections.abc.Hashable)` answered True for every config,
  and `hash(cfg)` raised `TypeError` for any that held a list or a mapping.
  `StructuredConfig.__init_subclass__` now declares each subclass unhashable
  before its `@dataclass` runs, and the base is declared the same, so the
  check answers False across the family and `hash()` raises whatever the
  fields hold. Equality is unchanged.

  - A config whose values were all hashable could be a dict key, a set member
    or an `lru_cache` argument, and can't now. Key by `cfg.fingerprint()`
    instead (see Added). In this package that covers `EventBusConfig` and its
    four backend configs, `PostgresLockConfig`, `PackSpec`, `RateLimit` and
    `RetryConfig`, each always or with its defaults.
  - A config can no longer be a dataclass field default, since dataclasses
    refuses a default whose type is unhashable. Write
    `field(default_factory=...)`.
  - `@dataclass(unsafe_hash=True)` on a config is refused by dataclasses,
    because the declaration is already in the class. Write `__hash__` instead.
  - A subclass that writes `__hash__` in its body keeps it. One that writes
    `__eq__` alone keeps it and stays unhashable under `eq=False`, and is
    refused with `TypeError` at its first construction under `eq=True`, where
    the decorator would pair that equality with a hash over every field.
  - A hand-written hash reaches a subclass that keeps the equality it was
    written beside: an undecorated one, or one declared `eq=False`. A subclass
    whose `@dataclass` generates an equality of its own is refused with
    `TypeError` at its first construction, since an identity hash, or one
    reading a `compare=False` field, need not agree with it. Write `__hash__`
    and `__eq__` in its body, or declare `eq=False`.

- **`fields` must be a sequence of strings.** `EntitySourceIndexSource`
  refuses, with `ValidationError` naming the value given and carrying the
  ontology id in its context:
  - **a bare string**: `fields="name"` used to be refused as four unknown
    fields named `'a', 'e', 'm', 'n'`;
  - **anything that is not a sequence**: a `set`, a `frozenset`, a mapping,
    `dict.keys()` or a generator. **A set used to load**, composing its fields
    in whatever order it iterated; `fields=5` raised `TypeError`;
  - **a member that is not a string**: `fields=["name", 5]` was refused as an
    unknown entity field rather than as a non-string, and unknown names of
    mixed types (`fields=[5, "x"]`) raised a bare `TypeError`.

  The check is `refuse_non_sequence_of_names(names, *, role, context=None)`, in
  `dataknobs_common.index`. `dataknobs-data`'s `MultiFieldSource` and the
  registry's `index.fields:` use the same one. **Migration:** pass a list or a
  tuple, in the order the text should be composed: `fields=["name"]`,
  `fields=("name", "description")`.

- **An ontology attribute row, and a `resolver:` section, are read or
  refused.** Each value in an attribute row was coerced rather than checked,
  and a key nothing read loaded and was discarded. The worst case was
  `required: "no"`, which `bool(...)` read as a *required* attribute. A
  `resolver:` section was read with `.get("rungs")` alone, so any other key
  left a section with no `rungs:`, which built a cascade that matches nothing
  and reported success. Every case below now raises `ValidationError`, the
  type both load doors and both build doors document:

  | Written | Used to load as | Now |
  |---|---|---|
  | `required: "no"`, `"false"`, `1`, `0` | truthiness: `"no"` was required | refused: `true` or `false` |
  | `name: 5`, `name: null`, `name: ""` | `'5'`, `'None'`, `''` | refused |
  | `description: 5` | `'5'` | refused |
  | `type: 5` | `value_type='5'` | refused |
  | `enum_values: []` | not enumerated, the same as absent | refused: it would allow no value |
  | `enum_values: "CS"`, `[1, 2]` | `['C', 'S']`, `[1, 2]` | refused: a list of strings |
  | `field_type:` that names no record type | discarded | refused, listing the ten |
  | `field_type:` contradicting a `type:` that names a record type, such as `{type: integer, field_type: string}` | discarded | refused, naming both |
  | `entity_type: 2024`, `[L]`, `""` | an `int`, a list, `''` (the reference check compared `str(value)`, and stands down under `imports:`) | refused: a non-empty string |
  | `enum_values: [a, a]` | both kept | refused: each value once |
  | a key an attribute row does not read, such as `enum:` | discarded | refused, naming it and the seven that are read |
  | one attribute name twice on one entity type | both kept | refused |
  | `resolver: {rung: [...]}`, or any key but `rungs` | a cascade with no rungs, or the key discarded | refused by `build_resolver`, `async_build_resolver` and `refuse_unbuildable_rungs`, naming the key |
  | unread keys of mixed types, such as YAML `1:` beside `foo:`, on an attribute row, a `resolver:` section or a `taxonomies:` row | a bare `TypeError` from sorting them | refused, naming them as strings |

  `null` still reads as absent for `required` (`false`), `description` (`""`)
  and the rest, and a subtype may still redeclare an attribute its parent
  declares. `type:` stays open: an unknown vocabulary type such as `number`
  still loads, with no `field_type`. A `resolver:` section that is absent
  still gets the default three rungs, and `{}` and `rungs: []` still compose
  nothing. Neither load door reads `resolver:`, so neither refuses a stray key
  there; the build doors do.

  No ontology document that this workspace's tests and guides load changes:
  every `required:` in them is a boolean, and every `resolver:` section is
  absent, `{}` or `rungs:` alone. What was checked is documents. A section
  built in Python rather than read from a file could be an object that answers
  `.get` without being a `Mapping`; `resolver:` now refuses one, and an
  attribute row or an `attributes:` list must likewise be a mapping and a list
  (or tuple). The allowed keys are `RESOLVER_SECTION_KEYS`, exported from
  `dataknobs_common.ontology`. `dataknobs-data`'s `OntologyRegistry` reads the
  same set and still refuses first, before it opens a store, and it now
  refuses a `resolver:` or `index:` section that is not a mapping by name.

- **`PluginRegistry.create` and `create_async` take a `StructuredConfig` as
  well as a mapping.** The `from_config` / `from_config_async` constructors
  they dispatch to already accepted either, and a typed config given with an
  explicit `key` always reached the factory unchanged. Only the annotation,
  `Dict[str, Any] | None`, said otherwise. It is now `PluginConfig | None`,
  with `PluginConfig` (`Mapping[str, Any] | StructuredConfig`) exported from
  `dataknobs_common` next to `PluginFactory`. `Dict` became `Mapping` in the
  same change, on `get` and `get_async` as well, so any read-only mapping is
  accepted and carries a routing key. `typing.get_type_hints` resolves the new
  annotation once `dataknobs_common` has loaded.

  A typed config with no `key` on a `config_key` registry used to fail with
  `argument of type '...' is not iterable`, a message that named neither the
  registry nor the key. It now raises a `TypeError` that names both and says
  to pass `key=`. It is raised before `config_key_default` is consulted, so a
  default never stands in for a key that could not be read. It is still a
  `TypeError`, so an existing `except TypeError` keeps working. No call the
  old annotation admitted behaves differently. One call it did not admit
  does: an object that is not a `collections.abc.Mapping` but answers `in`
  and `[]` used to have its key read by duck typing, and is now refused the
  same way. Wrap it in a `dict`, or pass `key=`.

  `get` and `get_async` take any mapping, but not a typed config, because
  their factories are called as `factory(key, config)`.

- **An index source that drives another closes it.** `AliasSource` and
  `CallableSource` each drive an inner async iterator and forward what it
  yields, with a bare `async for`. That leaves the inner iterator suspended
  when the outer is closed, so its cleanup waits for the interpreter to
  finalize it -- a later turn of the loop, unordered against whatever the
  consumer does next. Both things a leaf reaches at its close are lost to
  that gap. Measured with `AliasSource` in front of the ontology adapter ---
  the composition an `index:` block with `aliases: true` builds --- the
  leaf's all-empty report arrived after the consumer had already handled the
  failure instead of with it; `CallableSource`'s documented use is *"a
  generator over an API, a file being parsed, a queue being drained"*, all
  three of which hold something a close is what returns. Both now drive the
  inner iterator under `aclosing_iter`.

- **An index build whose every row composes empty text is reported.**
  `EntitySourceIndexSource` validated `fields` against `TEXT_FIELDS` at
  construction so that a *misspelled* name was refused while the caller still
  held the mistake -- and could not catch a correctly spelled one the entities
  carry nothing under, which is the ordinary case for a live binding whose
  projection fills whatever columns the table has. That built an index that is
  not empty but full of rows equidistant from every query, which is worse,
  because an empty index has a report and this has an answer. `stream_items`
  now warns once per build, naming the fields and the source. Every row, not
  some: a binding holding the field on a third of its rows is legitimate, and a
  stream that yields nothing is the empty-index condition the construction
  refusals already speak for.

  **The report follows the stream's close rather than its end**, so the two
  consumers that most need it get it: one stopping on a failure and one
  stopping on purpose. A build that fails partway is exactly where *every row
  composed empty text* is worth knowing, because it is a candidate cause and
  the caller is about to decide whether to retry. The message says which of
  the two happened, since a count off an unfinished stream describes what was
  consumed rather than what the vocabulary holds. The stated cost: a caller
  sampling a short prefix can now be warned about a binding that fills the
  field on most of its rows but not its first few.


- **`build_resolver`'s refusal names a remedy that can build the rung.** The
  remedy is chosen from the rung's own mark, and there are three: a kind whose
  mark here declares `flavour: "sync"` is a rung this door builds as soon as
  the module the reason names is imported; a kind belonging to the other
  flavour goes to `async_build_resolver`; one that also reaches for data goes
  to a door holding a live handle. One sentence for all three sent two of them
  to a door carrying the identical mark.

- **Both resolver doors raise `ValidationError` for every way a composition can
  fail to build**, which is what their `Raises:` sections always said. A rung
  entry that is not a mapping, one naming no `kind:`, a `kind:` nothing
  registers and a factory's own refusal reached callers as `TypeError`,
  `ValueError`, `NotFoundError` and `OperationError` respectively. Each names
  the offending entry's position, and an authored `ValidationError` from a rung
  factory is read back out of the registry's bounded wrapper -- the diagnosis
  that says which handle was missing.

- **`SourceDescription.declares` is `frozenset[str] | None` and has no
  default.** *Cannot enumerate* and *holds nothing* were one value: a source
  that omitted the field claimed to hold no types at all, which is a complete
  closed answer a reader is entitled to act on. `None` now means the first and
  `frozenset()` the second, and a source that says neither does not construct.
  Every construction names the field.

- **`Ontology.structure_for` and `AsyncOntology.structure_for`**, the structure
  axis an ontology answers a name with, without building the rest of the
  taxonomy around it. `taxonomy()` reads it, and so does anything wanting an
  axis's *shape* rather than its content -- enumerating its nodes to compare
  two loads of one document is the case that drove publishing it. Such a caller
  asking through `taxonomy()` met the refusal of a
  `materialization.content: materialized` definition, which is about a half of
  the axis they never touch.

- **`dedupe_ordered`, `nodes_of` and `parent_edges_of`** in
  `dataknobs_common.hierarchy` --- what a backing's edges reduce to once they
  are `(child, parent)` pairs, with `None` for a child placed under nothing.
  Who is above whom, who is here at all, and in what order do not depend on
  whether an edge arrived as an assertion or as two columns of a row, and two
  backings had written the rules twice, one of the three copies
  character-for-character identical to its twin. A backing maps its own edges
  to pairs; the rules have one home.

- **`TAXONOMY_ROW_KEYS`**, the keys a `taxonomies:` row is read for here.
  Published because the check over them cannot be finished in this package: a
  row declaring `kind:` names a backing another distribution binds, and reads
  keys this one has never heard of.

- **`OntologyParts.taxonomy_specs`**, the `taxonomies:` rows as written.
  `source_specs`' counterpart, and carried for its reason: a row may name a
  backing this package binds no implementation of, and the door that does is
  in another distribution. Without it that door would re-read
  `config.taxonomies` for itself, which is a second reader of one section.

- **`assemble_ontology` and `assemble_async_ontology` take `structures=`** --
  the axes the calling door bound, keyed by the name each is reached under. A
  door holding a live axis over rows hands it over and the assembly files it;
  where the definition declares `materialization.structure: materialized` the
  snapshot is taken **of that axis**, rather than of an assertion read over
  edges the document never declared.

- **`DeclaredSignal.bounded_by_longest_form`**, on both twins, declaring
  whether a rung's enumeration is bounded by the vocabulary's longest declared
  form. `ScanningSignal` and `AsyncScanningSignal` set it; the default is
  False, matching `reads_surface_forms`' safe direction. Derived into the
  signal registries' metadata by `declared_signal_metadata()`, so a door
  holding a declared composition and no instances can ask which of its rungs
  depend on a number the source it is about to bind cannot supply — and refuse
  before anything is built.

- **`declared_signal_metadata(rung, base)`**, exported from
  `dataknobs_common.entity_resolution`: the registered metadata for a rung,
  with `reads_surface_forms`, `bounded_by_longest_form` and
  `bounded_by_form_edge` read off the class rather than restated beside it, and
  the class's `window_bounded` and `edge_bounded` answers published with them.
  Registering a rung is the extension point, and these keys are read at *load*
  time by doors that hold a composition and no instances — so a registration
  that omits one is not refused, it is never asked about, while the rung's own construction-time guard still fires. The
  facts are read with a default, so a rung written against the bare
  `MatchSignal` protocol rather than against `DeclaredSignal` can use it too;
  the class attribute is the single spelling in either case.

- **`OPTIONAL_COMPONENTS` on `StructuredConfigConsumer`**, with
  `optional_components()` and `accepted_components()` beside the existing
  `expected_components()`. `EXPECTED_COMPONENTS` means *must be supplied* and
  feeds `missing_components()` / `require_components()`; there was no spelling
  for a collaborator a consumer genuinely accepts and genuinely does not
  require. Declared in the only field there was, such a collaborator makes a
  correctly built consumer report itself under-wired --- the diff names it and
  the loud check raises, on an object with nothing wrong with it.

  The new field is read by `accepted_components()` alone. `missing_components()`,
  `missing_from()` and `require_components()` still read
  `EXPECTED_COMPONENTS` only, because an optional collaborator can never be
  missing and a second field feeding those diffs would be the first field
  again under a new name. A caller writing a `from_components(...)` call reads
  the union; a composing parent checking what it must satisfy reads the
  required half.

- **`Capability.SURFACE_FORM_LOOKUP`**, and the contract it declares. An
  `EntitySource` answers `by_surface_form` from forms **it** folded, with
  `default_normalizer` unless it was built with another --- and `frozenset()`
  means *ran and matched nothing*, which is what every cascade reads it as
  before falling through to a guessing rung. A source that cannot fold now has
  a way to say so: it withholds this capability from `describe()` and raises
  `CapabilityNotSupportedError` when asked, rather than answering over
  unfolded values. Both protocol twins state it; it had lived only in the
  in-memory implementation's private index, which is one implementation away
  from two packages answering the same question two ways.

  The contract has a **reader** as well as a writer. `MappingEntitySource` and
  its async twin declare the capability --- the index folds every entity's id,
  name and aliases when it is built, which is exactly what the member answers
  over --- and a rung that reads the member refuses at construction over a
  source that withholds it, rather than carrying a call that can only fail.
  Each rung kind declares whether it reads folded forms, as
  `reads_surface_forms` on the class and in the registry it is registered
  under; `exact`, `scan` and `lexical` do, `alias` does not. A consumer's own
  rung declares the same thing and gets the same guard.

  This reaches the composition **nobody wrote**, which is the one that needed
  it: a document declaring no `resolver:` section gets the default rungs, two
  of whose three read the member, and no inspection of the document can see
  that. The refusal is where the rungs are constructed, which is the one place
  holding both the composition and the source.

- **`assemble_ontology` / `assemble_async_ontology`**, exported from
  `dataknobs_common.ontology`. Everything a vocabulary carries that is not a
  bound source --- the id, the version, the two type tables, the taxonomy
  definitions, the imports, the codec, and which structure axes are copied at
  load --- comes off an `OntologyParts` and is the same for every door, so it
  is written once and the doors pass only what differs:

  ```python
  parts = build_ontology(config)
  entities = MySource(parts.declared_entities)
  onto = await assemble_async_ontology(
      parts,
      entities=entities,
      assertions=MyAssertions(parts.declared_assertions),
      describes=(entities.describe(),),
  )
  ```

  Published because the third door is in another distribution:
  `OntologyRegistry` (`dataknobs-data`) binds live sources and owns their
  lifecycle, and assembled a vocabulary of its own. A field added to
  `Ontology` now reaches all three doors rather than needing to be threaded
  three times, across a package boundary, with nothing checking.

- **`event_bus:` on `OntologyConfig`**, raw, beside `index:` and `resolver:`
  and for their reason: a section whose backends belong to other packages,
  which a module-level loader ignores and a registry reads. It is a declared
  field rather than a key read off the mapping beside it because every
  published construction door coerces its argument to this class first, so a
  section this class does not declare does not survive the trip.

- **`LexicalSignal` / `AsyncLexicalSignal` --- a rung for the query that does
  not spell the form.** Every other rung here answers a lookup, so a query
  carrying a typo reaches none of them. This one compares each window of the
  query against every form the vocabulary declares and proposes the ones that
  came close, with a span into the **query** and a score saying how close.

  ```python
  from dataknobs_common.entity_resolution import LexicalSignal

  rung = LexicalSignal(onto.entities)                  # threshold=0.85
  found = rung.candidates("my goldne retriver has been limping", k=5)
  found[0].evidence[0].matched_text                    # "retriver"
  found[0].evidence[0].kind                            # EvidenceKind.INFERRED
  ```

  Registered as `kind: "lexical"` in both registries. The evidence is
  `INFERRED` and `NATIVE`: the entity was proposed rather than found, and the
  number means whatever the configured scorer means --- so it stays out of
  `as_distribution()` by construction.

  `scorer` is the seam for a vocabulary large enough that the standard
  library's `difflib` stops being free; the default takes no dependency, and a
  consumer who needs the fast end passes `rapidfuzz.fuzz.ratio` and takes it in
  their own tree. `threshold` defaults to `0.85`, which is measured rather than
  chosen: a lower one does not find more entities, it finds the same ones at
  spans that run past them.

  `max_query_tokens` caps the query, and is off by default because it is the
  one parameter here that can cost an answer. The threshold bounds how *wide*
  a window may be; how many there are is the caller's token count, and each
  costs a scorer call per declared form where a scan's costs a dictionary
  lookup --- linear in the token count, and a nine-hundred-token paste over a
  five-hundred-entity vocabulary is two seconds of one CPU. A query over the
  cap is refused rather than truncated, because answering from the head of a
  paste is a plausible-looking answer to a question nobody asked.

  **The asynchronous twin runs its scan on a worker thread.** Every other rung
  in this family awaits a lookup and does arithmetic on the answer; this one
  scores every window against every form, which is CPU proportional to the
  vocabulary with no `await` inside it to yield on. Left on the event loop
  that is the whole scan's duration during which nothing else on the loop
  makes progress --- and neither the `ASYNC2xx` lint nor `assert_no_blocking`
  can see it, because the work is arithmetic rather than a syscall.

  **Its evidence is the first here that is `INFERRED` *and* carries a span**,
  which is why `Coverage` now reads the evidence's `kind` --- see *Changed*
  below. Adding this rung to a cascade adds candidates and never coverage.

- **`SurfaceFormCatalog` / `AsyncSurfaceFormCatalog` --- an optional protocol
  for a source that can hand over its forms.** One member,
  `surface_forms()`. `EntitySource` publishes lookups alone, so a query
  spelling no form has nothing to hand it; a near-spelling rung reads the
  vocabulary out instead.

  Separate from `EntitySource` rather than a member on it, on
  `AliasFormSource`'s precedent: that protocol is `@runtime_checkable` and
  consumers satisfy it structurally, so a member added to it turns every
  implementation we never see from conforming into non-conforming, silently
  and at once. `MappingEntitySource` and `AsyncMappingEntitySource` satisfy the
  new one for free --- their index is already keyed by the folded form.

  Both twins spell the member `surface_forms`, and a runtime-checkable
  protocol compares member *names* --- so `isinstance` alone cannot tell a
  synchronous source from an asynchronous one. The rungs ask the flavour
  separately and refuse with a message naming the one they found, because
  `entities:` is resolved before either registry sees it and the flavours are
  exactly what a configuration gets wrong.


- **`declared_candidates` --- the assembly a rung over declared forms owes,
  now on the package door.** Find your hits; this turns them into what the
  cascade expects. It groups them by entity so `k` counts **entities** rather
  than places, keeps the order the rung returned them in, and slices
  `matched_text` out of the query so the text and the span agree by
  construction. Evidence is `DECLARED` and scored `1.0` unless a rung passes
  `kind=` and `scoring=`, which is what a rung that *measures* does.

  ```python
  from dataknobs_common.entity_resolution import declared_candidates

  declared_candidates(self._located(query), k, signal=self.name, query=query)
  ```

  `DeclaredSignal` runs the same function, so a rung written against the bare
  `MatchSignal` protocol --- the escape hatch that base's own docstring names,
  for a backing that is not a dictionary lookup --- produces the same evidence
  shape as a shipped rung rather than a copy of it. A rung that narrows passes
  the ids its filter left standing as `admitted=`; one that does not omits it.

- **`BridgedOperation` and `bridged_operation()` --- one loop and one budget,
  for the span of one synchronous call.** A synchronous wrapper over an
  asynchronous object reaches that object more than once per public call (a
  chunked write per chunk, a batch per item, a stream per record), and both of
  the things governing those reaches belong to the *operation* rather than to
  the wrapper: the **loop**, because an object that bound state to one loop is
  unusable from the next, and the **budget**, because a timeout spent afresh on
  each reach is no bound on the call the caller made --- thirty seconds over
  twenty chunks is ten minutes.

  ```python
  def _operation(self):
      return bridged_operation(
          bridge=self._bridge, timeout=self._timeout,
          thread_name="dk-wrapper", label="Wrapper",
      )

  def do_many(self, items):                  # the public call
      with self._operation() as op:
          return [op.run(self._obj.do(item)) for item in items]
  ```

  A `TimeoutError` reaching `run` from the coroutine is distinguished from an
  expired wait by the deadline — except when it is already an
  `OperationTimeoutError`, which is passed through by type. A bridge reports an
  expired wait as the *builtin*, and this type is only ever constructed by
  `run` itself, so one arriving from the work belongs to an operation nested
  inside this one; relabelling it would name the wrong deadline and erase the
  one that expired.

  `timeout=` bounds the **work**, not the call. Ending an owned bridge happens
  after the budget is spent and waits up to `_TEARDOWN_DRAIN_SECONDS` for a
  cancelled coroutine to unwind, so `timeout + 5s` is the worst case a caller
  can observe. Only cleanup that awaits something slow — or ignores
  cancellation — spends it; the alternative is destroying that cleanup
  mid-flight, which is the defect the drain exists to fix. The same is true of
  `run_coro_sync(coro, timeout=...)`, which opens a throwaway bridge. Both
  docstrings and the guide now say so.

  A supplied `bridge` is used as-is and **left running**, because it belongs to
  whoever passed it; otherwise the operation owns one and leaving the block
  ends it, on the error paths too. `needs_loop=False` is for a call whose work
  turns out to be synchronous: it carries the deadline and allocates no thread.

  This is the counterpart to `SyncBridgeAdapter`, which is for a wrapper that
  *holds* a bridge across its own lifetime. A wrapper handed an object it does
  not own cannot own a loop past the call, and that is the shape three wrappers
  in this workspace had written by hand.

- **`OperationTimeoutError`**, raised when a `BridgedOperation`'s deadline
  expires --- either before a reach starts, in which case the coroutine is
  closed rather than started, or while waiting for one. It subclasses the
  **builtin** `TimeoutError` (not `dataknobs_common.exceptions.TimeoutError`,
  which shadows that name), so `except TimeoutError` keeps working. The
  distinct type is for the caller that must let the *operation's* deadline
  through a per-item error handler while still absorbing an item's own failure.


- **`Ontology.structures` is what a door *bound*, not only what it copied**,
  and `taxonomy()` hands back whatever is filed there under the name it is
  filed under. A snapshot is one kind of bound axis; a live backing over rows
  is another, and only the mode decides what a door must do *before* filing
  one. The mapping used to be consulted only where the definition declared
  `materialization.structure: materialized`, so an axis a door had bound over
  a live backing -- which means `on_demand` -- had no way to be reached at
  all: the accessor answered with an assertion read over an empty source and
  the vocabulary reported an empty axis with nothing saying why.

  One existing path answers differently, and it is the one the change is for:
  a `structures` entry filed under a name whose definition declares
  `structure: on_demand` is now honoured, where it was previously ignored in
  favour of the live read. `structures` is a public field a caller building an
  ontology directly may fill with any `Hierarchy`, so that is a real change for
  them -- and it is the same act as honouring the entry when the definition
  said `materialized`, which always happened. An axis declaring a copy and
  supplying none is refused on the same condition and with the same message; an
  axis with no entry at all is still built per call from the assertion source.

- **A `taxonomies:` row refuses any key nothing reads**, not only `kind:`.
  `_build_taxonomies` reads six, and every other key on such a row went on
  loading and being discarded -- a misspelt `materialisation:` configured
  nothing and said nothing, which is the failure the rule below is about.
  A row declaring a `kind:` is passed over here and checked by whichever door
  binds that backing, since the keys it reads are ones this package has never
  heard of; the two halves meet at the `kind:` discriminator.

- **A `taxonomies:` row declaring a `kind:` is refused rather than dropped.**
  `TaxonomyDefinition` reads six keys and `kind:` is not one of them, so a row
  spelling `kind: column` loaded with that key and every key beside it
  discarded -- as an assertion axis over assertions the document never
  declared, answering empty for every walk. Both module-level doors now refuse
  it, naming the axis, the kind and `OntologyRegistry`, which is
  `_refuse_live_sources`' sibling for the other half of a document. An axis
  over this document's own assertions declares no `kind:` at all, which is
  unchanged and is what the refusal says.

- **`EntitySource.fetch_origins` and its async twin now answer
  `list[Record | None]`**, one slot per ref in the order they were passed,
  rather than `dict[SourceRef, Record]`. The mapping was not a type any
  implementation could return: `SourceRef` is compared field-wise so that two
  references naming one row are one reference, its `locator` is a mapping, and
  a type that answers `Hashable` and then raises at the call is not a shape
  this package ships. Every implementation that existed answered `{}` and
  satisfied the declaration only by being empty --- the single value of that
  type anything could build.

  A positional answer loses nothing to the mapping and reports what it would
  have dropped: the caller already holds `refs`, so any pairing it wants is
  reconstructible, while a ref that reached no row is a `None` in its own slot
  instead of an absent key, and two refs naming one row stay two slots.
  `len(result) == len(refs)`, always. `MappingEntitySource` and its async twin
  answer all-`None` of the right length, which is a claim about the refs
  passed rather than a value that was correct only because it was empty.

- **`Coverage` counts `DECLARED` evidence spans**, where it counted every
  span that was not `None`. No shipped composition changes: until
  `LexicalSignal` there was no rung whose evidence was `INFERRED` *and*
  located, so *inferred* implied *unlocated* by construction and the two
  tests were one. A near-spelling proposal is located --- it knows exactly
  which words it scored --- so the implication had to become a condition or
  the field would change meaning under the first cascade holding such a rung.

  `DECLARED` is the half kept, because *what the vocabulary accounted for* is
  the question `matched` and `unmatched` are read for, and a near-spelling
  proposal is a rung reporting that the vocabulary accounts for **none** of
  what the query said. Counting the words it scored would delete the residue
  that proposal is evidence for --- the maintenance line `unmatched` exists to
  give. It would also let an *overreaching* window widen `matched` on a query
  with no typo in it, since a measured rung reports every window that cleared
  its threshold and one padded by a neighbouring word still does.

  Nothing is hidden: the proposals are candidates, they carry their spans, and
  `explain()` hands the evidence over with its `kind`. A consumer wanting
  everywhere any rung read something builds it from those; coverage answers
  the narrower question, which is the one that is hard to reconstruct.

- **A rung written on `DeclaredSignal` can now carry a measured score.** The
  two bases gained `kind` and `scoring` as overridable class attributes, and
  `FormHit` gained an optional `score`. A rung that sets none of them is
  unchanged: the defaults are the three constants the base wrote
  unconditionally before, so every shipped rung and every consumer rung
  produces exactly the evidence it did.

  What it buys is that a rung proposing an entity the query did not spell no
  longer has to drop to the bare `MatchSignal` protocol and reimplement the
  assembly to say so. A hit's score is its own where it measured one and `1.0`
  where it did not; a candidate's is the best of its hits'.


- **`BridgedEntityResolver` takes `bridge=` and answers `aclose()`, and builds
  its loop thread on first use.** It is now a `SyncBridgeAdapter`. Hand several
  resolvers the same bridge and they share one thread; a bridge passed in
  belongs to the caller, so `close()` leaves it running. `aclose()` and
  `async with` are the teardown forms for a holder that is itself on a loop,
  and they await the teardown rather than putting it through the bridge. Constructing one no
  longer allocates a thread — that happens on the first `resolve`. Its
  forwarding methods, their signatures and the fact that it does not close the
  resolver handed to it are all unchanged.

- **`KeyCodec` and `StrCodec` are on the top-level door**, beside the `Ontology`
  that now requires one. A required constructor argument whose only two possible
  values were published a module deeper is a name withheld at the moment it
  became mandatory.

- **`Ontology.codec` and `AsyncOntology.codec` are keyword-only.** A required
  field may not follow a defaulted one, so the codec lands at position nine —
  where `structures` used to be — and a nine-positional construction would bind
  a structures mapping to a codec. Both are objects, so nothing reports it at
  the construction and the first symptom is a rendered key somewhere else.
  `kw_only` keeps the field required while making the misbinding unspellable.

- **`TreeProjection` is generic in the node key.** It holds a `ParentChoice`,
  which picks a parent from `Sequence[K]`, and a `ProjectionContext[K]` travels
  with it — so a holder that named the policy bare pinned both to `str` and left
  a consumer's non-`str` axis unable to declare a projection over itself.

- **`EntityType`'s parent moved out of `metadata`** into the `isa` field above.
  While it lived in the open dict the loader copied a row's `metadata` wholesale
  before folding the declared `isa:` in, so a document writing the parent one
  level down reached the type lattice without passing the check that refuses an
  undeclared one. `ENTITY_TYPE_ISA_KEY`, the constant that named the parking
  spot, is gone with it.

- **`MappingHierarchy.snapshot` and its asynchronous twin take `cache=`** — both
  drive a walk, and both dropped the caller's memo. A caller who snapshotted a
  live axis and then walked the same axis paid for the descent twice: over a
  thirteen-node axis, twenty-six backing calls where thirteen suffice, with
  identical answers either way. The memo reaches the walking branch only — an
  axis that publishes `parent_edges` is asked once and never descends, so
  supplying one there saves nothing and is not an error.

- **A bulk member that answers the wrong number of replies is refused by
  name.** `BulkHierarchy` states a positional contract — one reply per node
  asked about, in the order asked, an empty sequence where there is no answer —
  and the natural implementation breaks it, because a query returning one row
  per match returns no row for a node with none. Every walk already caught the
  breach, by pairing the frontier with its replies under `zip(strict=True)`:
  `ValueError: zip() argument 2 is shorter than argument 1`, which names an
  argument position and neither the backing, the member, nor the counts. The
  refusal now happens where a bulk member answers and says all three; the
  strict pairings stay, as the assertion that the check ran.

- **`Coverage` holds offsets rather than text, and reports what the evidence
  *located* rather than what reached a candidate.** `matched` is the union of
  the evidence spans — merged, ordered, half-open into `query` — and
  `unmatched` is the residue, each interval trimmed of the whitespace that
  bounded it. Both were `tuple[str, ...]`; `matched_text()` and
  `unmatched_text()` recover the strings.

  Spans because the text is derivable from the position and the position is
  not derivable from the text: a phrase occurring twice has one string and two
  places, and a report naming the string cannot say which.

  The reading changes with the type, and deliberately. Evidence carrying no
  span contributes nothing, so a resolution whose only hits came from a rung
  that cannot locate a match — a cosine neighbour, a fused or decayed
  candidate that inherited one — comes back with `matched` empty and the whole
  query `unmatched`. That is the line a consumer maintaining a vocabulary acts
  on: no declared form was found in the text and a guess is being offered
  anyway. The older all-or-nothing rule reported a vector-only hit and an exact
  one identically, because both had produced a candidate.

- **A declared rung's evidence carries a span, and `matched_text` is the slice
  it points at.** `ExactNormalizedSignal` and `AliasSignal` reported
  `span=None` and `matched_text=query`; they now report the extent the fold
  kept — `"  Beagles  "` matches at `(2, 9)`, not `(0, 11)` — and the text at
  that extent, in the caller's own casing. The two fields agree by
  construction rather than by trust.

- **`ResolutionRef` records which rung placed it and what kind of match that
  was.** It gains `signal`, `kind` and `span`, drops `signals`, and
  `runners_up` becomes a tuple of `RunnerUp`, each carrying a `MatchEvidence`.
  A stored resolution is only worth storing if it can still be judged, and
  `signals` — a mapping of rung name to score — recorded which rungs fired
  while recording nothing about what any of them meant; a runner-up as an id
  beside a bare float had the same hole one field over, and a bare float is
  also the per-result scoring this family already refuses one level up.
  `EvidenceKind`, `MatchEvidence` and `RunnerUp` join `ResolutionRef` on the
  `dataknobs_common.ontology` door, since a type a published type carries has
  to be reachable from the same place.

- **`dataknobs-common` declares one dependency**, `typing-extensions`, scoped by
  marker to Python below 3.13. PEP 696 type-parameter defaults are `typing`'s
  only from 3.13 while `requires-python` is `>=3.12`, and
  `dataknobs_common.hierarchy` needs one at *runtime* rather than only for type
  checking. A 3.13 install already resolves to nothing, and the entry deletes
  itself when the floor rises. It is pure typing support and declares no
  dependencies of its own, so a 3.12 install adds exactly one pure-typing
  package and a 3.13 install adds nothing at all.

### Documentation

- **The anchored-view and hierarchy guides stop teaching `assertions is
  None`.** Both named it as *the question to ask*, and neither is wrong about
  its own half --- which is why this could not be fixed by editing either
  alone: the field really is `None` for an axis built with no source, and the
  one shipped producer of a live axis really does always construct one. They
  now point at `has_edge_annotations()`, and the registry guide's *Nothing
  constructs an `Assertion` for a row* says the same thing from the other
  side, where a reader of that page will meet it.

- **The entity-resolution guide separates a spelling *convention* from a
  *typo*, and routes each to the thing that can answer it.** *When the query
  does not spell the form* taught rungs that probe the index as it is, and the
  index is keyed on folded declared forms -- so no rewriting of the query
  reaches a form whose own spelling has to be rewritten too. Both sides have to
  be folded by one function and the only place that happens is
  `load_ontology(..., normalizer=...)`, which the section now names and links
  to. Reaching for `LexicalSignal` on a convention returns an answer often
  enough to matter and the wrong one often enough to matter more: measured over
  sixteen multi-word names, folding at the index ranks the intended entity
  first 16 of 16 and the rung ranks it first 10 of 16, every miss being a
  compound whose head noun is itself a declared entity. The behaviour is not
  the defect and nothing changed in the rung; the routing was.

- **The ontology guide's `normalizer=` keyword gains the worked fold.** Two
  sentences became a runnable block contrasting the default with a
  convention-folding one over three spellings of one name, and the paragraph
  that says why this is the only place a convention can be answered.

- **The roll-up guide says what `unplaced` means on a vocabulary with two
  axes.** The field docstring and the guide's summary table were already exact
  -- *nodes this axis does not carry* -- and only on a single-axis vocabulary
  does that coincide with *nodes this vocabulary does not carry*. With two axes
  they are two populations with opposite remedies: a declared entity tagged on
  the wrong axis, where the entity is fine, and a node id carried nowhere,
  where the tag is wrong. A new section carries a two-axis worked case, the
  table of remedies, and the one lookup that separates them --
  `ontology.entity(node_id)`. Measured over a thirty-one-row corpus on a
  six-type vocabulary, four of five unplaced nodes are of the first kind, which
  a single-axis worked case cannot exhibit. The worked fence is unchanged.

- **The roll-up guide's narrowing paragraph names the member that narrows.**
  `ontology_support` counts every vocabulary a corpus names, held or not, and
  narrowing that answer to the ones a deployment actually holds is
  `dataknobs-data`'s `OntologyRegistry.ontologies_in_play`. The paragraph names
  it, says what the narrowing drops and that `ontology_support` is the door
  back to it, and points at the registry guide by absolute site URL, since no
  relative path between two package trees resolves from both.
  `OntologySupport`'s own docstring is reached from two distributions for the
  same reason, and says so: the second is a filter over the first rather than a
  second count.


- **The sync-bridge guide says how long a bridge has to live, not just what it
  costs.** Thread cost is the cheap half of choosing a scope; the other half
  is that an object can bind itself to the first loop it runs on — an
  `asyncpg` pool acquired by `connect()` belongs to that loop and no other —
  so a wrapper's bridge scope is bounded by its object's lifetime, and a
  wrapper handed an already-connected object cannot reach the loop that
  connected it. That is what `bridge=` is for there, and the guide now says
  so, with the reason the failure is easy to miss: an uncontended
  `asyncio.Lock` never reaches `_get_loop`, so an in-memory store survives any
  amount of loop churn and a test suite built on one reports green.


- **The anchored-view guide now carries a worked call site that is executed.**
  Two fences — the vocabulary and the code that reads it — with a workspace test
  that writes the first to disk, runs the second against it, and asserts the
  executed copy is character-identical to the published one. The guide is the
  third to carry the pair, after the ontology and entity-resolution guides.

  It is run from the workspace root rather than from inside the package, which
  is the point: a test living beside the code can reach a name whether or not
  the door exports it, so it cannot fail for the one reason this test exists.

### Licensing

- **Relicensed from MIT to Apache-2.0.** This version and every later version
  of `dataknobs-common` is licensed under the Apache License, Version 2.0. **All
  previously released versions remain under the MIT License**, on the terms
  under which they were published — the change is not retroactive, and the MIT
  text is preserved in `LICENSES/MIT-historical.txt`. Distributions now ship
  `LICENSE` and `NOTICE`, the package metadata declares
  `License-Expression: Apache-2.0`, and every shipped source file carries an
  SPDX `Apache-2.0` header. Building the package now requires
  `hatchling>=1.27`, which is where that metadata became expressible.

## v3.2.0 - 2026-09-02

### Added

- **`PluginFactory[T]`**, the exported alias for the three shapes a
  `PluginRegistry` accepts under a key: a class, a callable returning an
  instance, and a callable returning an *awaitable* instance. The third is
  new to the declaration — the class had accepted it at runtime and
  documented registering it since it grew `get_async`, while the annotation
  excluded it, so the exclusion reported as a type error against the
  documented pattern's own tests. It is exported because `get_factory()`
  returns one and `copy()` returns a mapping of them: public surface whether
  or not it had a name.

- **`Capability.VECTOR_PERSIST`, `Capability.VECTOR_INDEX_TUNING` and
  `Capability.VECTOR_DOCUMENT_API`,** with a `vector_storage` family in
  `CAPABILITY_FAMILIES`. All three are for the vector stores in
  `dataknobs-data`, whose family had no way to say which of its public
  operations a given backend actually supports. `VECTOR_PERSIST` carries a note
  on the member itself that it is instance-scoped: a store can have `save()`
  and `load()` and still not persist, so declaring it from a `ClassVar` claims
  a guarantee the instance cannot keep. `VECTOR_DOCUMENT_API` marks
  *server-side* embedding specifically — the portable text path is
  `VectorStore.bulk_embed_and_store`, which every backend has — because the
  two differ in whether the caller can later tell which model produced a
  vector.

- **`supports_capability(host, capability)`** — the non-raising half of the
  guard pair, exported alongside `require_capability`. The two answer the same
  question and now share one implementation, so they cannot read a host
  differently; `require_capability` is defined in terms of this one.

  It exists for the caller that means to *branch* rather than to insist, and
  specifically for the caller whose host is not statically known to be a
  contract host — an attribute typed `Any`, an object a consumer handed in, a
  plugin loaded by name. `host.supports(...)` raises `AttributeError` on such
  an object; `require_capability` already tolerated it and read it as "no", and
  a caller asking first had no way to get that same reading. Where the host's
  type is known, `host.supports(...)` remains the direct form.

- **`is_async_callable` — "will calling this produce an awaitable?", answered
  for objects too.** `inspect.iscoroutinefunction` answers for *functions* and
  reports a callable **object** whose `__call__` is an `async def` as
  synchronous. That shape is not exotic; it is how anything stateful is
  written — an embedder holding a model handle, a client holding a session, a
  callback holding a counter — and every caller that branches on the answer
  then does the synchronous thing to something asynchronous. Calling an async
  callable without awaiting it raises nothing: it returns a coroutine object,
  which is truthy, non-`None`, and quietly discarded.

  Declared as a `TypeGuard`, so it narrows in the `True` branch and is a
  drop-in for `asyncio.iscoroutinefunction` at a call site that awaits inside
  it. Non-callables answer `False` rather than raising, because callers ask
  about arbitrary configured values.

  Two shapes the obvious implementation gets wrong are handled: a
  `functools.partial` **around a callable object** (`partial.__call__` is a C
  dispatcher, so asking it about the wrapped object answers about the wrong
  object — binding arguments onto a stateful embedder is an ordinary thing to
  do, and this is just the two supported shapes composed), and a **class**,
  which is callable and returns an instance rather than an awaitable however
  its `__call__` is declared.

- **`run_callback` — call a consumer's callback and await it if it turned out
  to be awaitable.** The counterpart to `is_async_callable`, and the one to
  reach for unless the synchronous branch has to do something *other* than
  call inline. The two answer the same question at different moments, and the
  moment decides which is usable: a caller that *offloads* has to classify
  before calling, because there is no offloading a call already made;
  everyone else can judge the **result**, which is strictly more robust —
  it also catches a plain `def` that returns a coroutine, which no amount of
  inspecting the callable ever will.

  Extracted rather than invented: `CallbackRegistry.fire_async` had carried
  this exact three-line judgement inline since it was written, and it now
  calls the helper. The absence of a shared spelling is why fourteen
  dispatches in `dataknobs-data` each answered the question independently, and
  eleven of them answered it wrong or not at all.

- **`copy_structure` — the copy between `dict()` and `copy.deepcopy()`.** It
  rebuilds nested dicts and lists and passes every other value through
  unchanged, so mutating the result never reaches the source while the leaf
  objects it holds are never duplicated.

  Only `dict` and `list` are rebuilt. A `set` is the pass-through worth
  naming, because it is the mutable one: `add()` on a set reachable from the
  result reaches the source. Nothing nests below it — a set cannot hold a dict
  or a list — but the set itself is shared.

  A shallow copy isolates one level, which is the gap a "returns a copy"
  docstring most often turns out to have: every nested container in the result
  is still the source's own object. `copy.deepcopy` closes that gap but
  overshoots — a structure assembled in Python may hold a connection pool, a
  provider, or a lock, and duplicating one silently gives its owner a second;
  a value that cannot be pickled raises out of what was meant to be an
  ordinary read. It is also about twice the cost.

  The optional `seen` memo makes a self-referential structure terminate rather
  than raise `RecursionError`, and keeps a subtree shared between two keys
  shared on the way out. Pass one memo across the several calls that build a
  single hand-out; omit it otherwise.

  Promoted from a private helper in `dataknobs-config`, which now imports it.
  The extraction surfaced a defect the private version's call sites never hit:
  the memo is keyed on `id()`, and an id is only unique among live objects, so
  a source freed between two calls sharing one memo could have its id reused
  and the memo would answer for an unrelated object. It now holds a reference
  to every source it has seen, as `copy.deepcopy` does for the same reason.

- **`run_callback_off_loop` — the same dispatch, with the synchronous branch
  kept off the event loop.** `run_callback` runs a synchronous callback
  inline, which is right for a predicate or a per-record transform and wrong
  where the callback is the consumer's chance to *do* something: an I/O
  provider's write, a buffer overflow flush, a per-batch completion hook. Such
  a callback plausibly opens a file or a socket, and a blocking call inside an
  `async def` stalls every other task on the loop for its duration. This one
  awaits an async callable directly and hands a synchronous one to
  `asyncio.to_thread`.

  Extracted rather than invented: dispatches across `data` and `fsm` had each
  hand-written the same predicate-plus-offload, and half of the sibling
  dispatches beside them omitted the offload entirely — which is what a rule
  spelled out at each site rather than named once produces. The pair now
  states the choice, and it is a property of the surface: a thread hop costs
  real microseconds, and the consumer's callback no longer runs on the loop
  thread, so a callback touching state that is not thread-safe changes
  meaning. Both are reasons to choose deliberately rather than to leave the
  choice unmade.

  **Convergence is under way rather than finished.** Every hand-written copy
  in `data` and in `dataknobs_fsm.io` / `dataknobs_fsm.execution` now
  delegates. Copies remain in `dataknobs_fsm.patterns`,
  `dataknobs_fsm.functions`, `dataknobs_fsm.execution.async_engine` and in
  `bots`, `llm` and `xization` — 28 sites asking the wrong predicate and 34
  making no judgement at all. Each changes behaviour for a callable object
  when it converts, so each needs its own proof; `tests/test_async_callable_adoption.py`
  measures the remainder and scopes the guard to what has actually been
  brought to zero.

  It also catches the one shape `is_async_callable` cannot: a plain `def` that
  returns a coroutine builds it on the worker thread without running any of
  it, and the result is awaited here, on the loop.

  `run_callback` and `run_callback_off_loop` are now re-exported from
  `dataknobs_common` alongside `is_async_callable`, so the three are found
  together.

### Changed

- **`lifecycle`'s teardown table now scopes its blessing of `async def
  close()`.** That row holds for a collaborator whose shape the holder knows
  statically, which is the case these helpers are for. It does not extend to a
  collaborator held in a heterogeneous registry, where the method's name is the
  only thing the holder can route on and an `async def close()` is
  indistinguishable from a synchronous one until its coroutine has already been
  discarded.

- **`PluginRegistry.get()` and `get_async()` no longer re-wrap a
  `NotFoundError` raised by the factory itself.** Both now pass a
  `NotFoundError` or an `OperationError` from the factory through unchanged,
  which is what `create()` and `create_async()` have done since the class was
  generalized; every other exception is still wrapped. The wrapper exists for
  a stated reason — a factory builds a backend from deployment config, so its
  failure text is a driver's or an SDK's and can carry the connection URL it
  was handed — and that reason does not reach our own error types, whose text
  we wrote and already bounded. The visible change is for a composite factory
  that resolves a sub-component through another registry and misses: through
  `get()` that arrived as `OperationError("Failed to create plugin '<outer>'
  (NotFoundError)")` with the real error on `__cause__`, and now arrives as
  the `NotFoundError` itself, so a caller's `except NotFoundError` catches it.
  The rule is stated once on the class, and each method's `Raises:` now lists
  it — `get()` had never listed `OperationError` at all and `get_async()` had
  carried no `Raises:` block.

### Fixed

- **`validate_type` admitted a Protocol's async twin, because a
  `@runtime_checkable` check asks only whether a member is present.** A
  Protocol and its async counterpart — the same member name, one `def` and
  one `async def` — satisfy each other under both `isinstance` and
  `issubclass`, so a registry gated on the synchronous half accepted an
  implementation whose method was `async def` and `create()` handed the
  caller an object returning a coroutine. Nothing raised: the value is
  truthy and not `None`, and the only trace was a `RuntimeWarning` at
  interpreter shutdown naming the implementation rather than the registry
  that let it through. Four such pairs ship in this repository, and the
  documented promise that `validate_type` catches a structurally wrong
  backend at registration rather than at use did not hold for any of them.

  Both checks now compare each declared member's async-ness against the
  candidate's and refuse a mismatch in either direction, naming the
  registry, the key, the member and which side is which. Properties are
  skipped, having no async-ness to disagree about, as is a member the
  candidate lacks entirely — that remains the presence check's business.

  The question is asked inside the gate rather than settled by renaming the
  colliding members, which reaches a twin pair a *consumer* defines and not
  only the pairs shipped here, and which leaves `isinstance` exactly where
  it was: it still answers `True` in both directions, because that answer
  belongs to the language rather than to this registry. No exported name,
  signature or conforming registration changes.

- **A synchronous `get()` or `create()` handed the caller an un-awaited
  coroutine when the factory was asynchronous, and `get()` cached it.**
  Neither method asked whether the factory's result had to be awaited, so an
  `async def` factory produced no exception and no log line — only a
  `RuntimeWarning` at interpreter shutdown, attributed to the factory rather
  than to the registry. Through `get()` it was worse: the coroutine became
  the cached instance, so the first caller awaited it successfully and every
  later caller received the same exhausted object and a bare
  `RuntimeError: cannot reuse already awaited coroutine` naming neither the
  registry nor the key. The failure was also inverted with respect to
  `validate_type` — a registry that gated raised cleanly, and one that did
  not was silent, so the stricter configuration was the safer one by
  accident. Both methods now refuse an awaitable before anything is cached,
  naming the registry, the key, the factory and the async method to call
  instead; a gated registry gives that same message rather than the type
  guard's, which said the factory "must return a Handler instance" and sent
  the reader to change the factory.

- **`get_async()` did not await every awaitable, and discarded the type
  guard's message.** It tested its factory's result with
  `asyncio.iscoroutine` while `create_async()` used `inspect.isawaitable`, so
  a factory returning a future or any other `__await__` object was awaited by
  one and handed back un-awaited by the other. Separately, its `except
  Exception` re-wrapped the `validate_type` guard's own `OperationError`, so
  a type failure arrived as `"Failed to create plugin 'h' (OperationError)"`
  — alone among the four entry points in saying nothing about what was
  wrong. Both are consequences of the same absence: the four factory-
  invocation sites each decided independently how to call a factory, whether
  to await the result, which predicate settled that, and which errors to
  re-wrap. They now share one invocation seam, parameterised by the two
  things that genuinely differ — the call arity, and whether the caller can
  await — so the two arities are stated in exactly one place. The
  `_factories` comment asserting that "every factory is invoked as
  `factory(key, config)`" was wrong for both `create` methods and is
  corrected.

- **`PluginRegistry`'s class-factory gate refused the implementation it exists
  to admit, whenever `validate_type` was a Protocol carrying a property.**
  `issubclass` rejects such a Protocol outright — the whole call, not the
  offending member — so the gate did not judge the class and reject it: it
  raised `TypeError: Protocols with non-method members don't support
  issubclass()` before any class was judged, on the conforming class as
  readily as on a wrong one, naming neither the registry, the protocol, nor
  the class. Passing the identical class to a registry with no `validate_type`
  worked, so the constraint was strictly worse than its own absence — it
  rejected the right shape and gated nothing, because the shape it exists to
  exclude was never evaluated. Only class factories reached it; a callable
  factory skipped the branch entirely, which is why a registry could carry the
  defect while its tests passed.

  Such a Protocol is now checked against its declared members. That is the
  same check `issubclass` performs for a method-only Protocol, so a
  property-carrying Protocol and its method-only twin reach the same verdict on
  the same class. A Protocol that was never decorated `@runtime_checkable` is
  the other way the check cannot run, and is reported at registration naming
  the missing decorator, rather than passing registration and failing at
  `create()` for an unstated cause; a `validate_type` that is not a class at
  all still raises `issubclass`'s own `TypeError`, which is the disposition
  `resolve_class` documents for the same condition.

  Both gates now share one implementation. `set_default_factory` had its own
  copy, which named neither the class it rejected nor the registry that
  rejected it; every rejection from either gate now names the registry, the
  base, the class, and any missing members.

- **`DataknobsError` documented its two context arguments as merged, and they
  are not.** The constructor resolves `details or context or {}`, so the first
  *non-empty* argument becomes both attributes and the other is discarded — a
  consumer following the docstring and passing halves of one dict to `context`
  and `details` would silently lose one of them. Corrected on
  `DataknobsError`, on `RateLimitError`, which carried a copy of the same
  sentence, and in the API reference. Behaviour is unchanged; only the claim
  about it was wrong.

- **`run_callback` and `run_callback_off_loop` handed back an un-run async
  generator instead of refusing it.** `inspect.iscoroutinefunction` answers
  `False` for an async generator function, so the synchronous arm called it —
  which merely *constructs* an async generator without running a line of its
  body — and `inspect.isawaitable` answers `False` for that object, so the
  result-level net did not catch it either. The generator came back as the
  callback's return value: truthy, non-`None`, and indistinguishable from real
  data until something downstream tried to use it. All three spellings were
  affected: an `async def` with a `yield`, an object whose `__call__` is one,
  and a plain `def` that returns one.

  Both helpers now raise `TypeError` naming the shape and the alternative.
  Refusing rather than consuming is deliberate: collecting a generator means
  choosing a policy — every item, the first, a bounded prefix — that belongs
  to the surface that knows what the items are for. This follows
  `RetryExecutor.execute_sync`, which meets the same class of problem and
  rejects rather than guessing.

- **An unclosed `SyncLoopBridge` could not be reclaimed, reported, or
  collected.** The loop thread's target was a bound method of the bridge, and
  `Thread` holds its target for as long as the thread runs — so a bridge
  nobody closes, which runs forever, was referenced by its own live thread and
  could never be collected. It sat unreachable from any caller and alive in
  `threading._active`, holding its event loop and that loop's self-pipe
  descriptors for the life of the process, past the reach of any finalizer
  that might have said so. The target is now a module-level function taking
  the loop and the ready event, so a dropped bridge *is* collected: it emits a
  `ResourceWarning` naming its loop thread and tears itself down. The teardown
  is skipped during interpreter finalization, where joining a daemon thread
  would wait on a thread that can no longer answer; the warning is not.

  Nothing about this leak was observable before. The thread is a daemon so it
  never delayed exit, the object went on working, and nothing raised — a
  server building one bridge per tenant accumulated both a thread and a pair
  of descriptors per tenant, silently.

- **A bridge given a `thread_name` was invisible to the leaked-thread guard.**
  `live_dk_daemon_threads` and `assert_no_leaked_bridge_threads` matched two
  fixed names, so any bridge constructed with the documented `thread_name=`
  argument — offered for diagnostics — was watched by nothing. Bridges now
  register their thread names, exposed as `bridge_thread_names()` and folded
  into the new `dk_daemon_thread_names()`, which the guard resolves on entry
  *and* on exit. Resolving it twice is what covers a name first used inside
  the block, which is the block most likely to have introduced it. A
  caller-supplied `names` set is still normalized once, so a one-shot iterable
  still works.

  `DK_DAEMON_THREAD_NAMES` keeps its meaning — the two default names, for
  scoping an assertion to one of them — and is no longer the whole watch set.

- **`CallbackRegistry.fire` refuses an async callback that is an object.** The
  guard asked `inspect.iscoroutinefunction`, so a callback whose `__call__` is
  an `async def` was classified as synchronous and *called* instead of
  refused — producing a coroutine that was dropped on the floor. No exception,
  no callback, no trace. It now asks `is_async_callable`, and raises the same
  `TypeError` it always raised for an `async def` function. `fire_async` was
  never affected: it has always judged the result with `inspect.isawaitable`.

## v3.1.0 - 2026-08-26

### Added

- **An unknown-key policy on `StructuredConfig`.** `from_dict` projects a
  dict onto the declared fields and drops the rest, which is right for a
  config travelling with the routing key that selected it and wrong
  wherever every field has a working default — there a misspelled key does
  not fail, it succeeds against the wrong thing. A class now says which of
  the two it is:

  - `_UNKNOWN_KEYS: ClassVar[Literal["ignore", "raise"]]` — `"ignore"` by
    default, so no existing config class changes behaviour. Under
    `"raise"`, a key matching no field after `_normalize_dict` is a
    `ValueError` naming it, offering the nearest accepted spelling, and
    listing the accepted set.
  - `_INPUT_KEYS: ClassVar[frozenset[str]]` — input spellings
    `_normalize_dict` consumes that are not themselves fields, unioned
    across the MRO so a subclass declares only what it adds. It widens what
    is accepted and what the error offers, so a caller who wrote
    `connection` is answered with `connection_string` rather than with a
    list that appears not to contain it.
  - `accepts(key)` (classmethod) — whether `from_dict` will consume a key.
    The question a caller composing a config for a statically-unknown
    target has to be able to ask, since under `"raise"` an optional key
    that only some targets have can no longer be supplied speculatively.

  The discriminator and metadata keys the object-graph layer owns
  (`backend`, `class`, `factory`, `name`, `type`) pass through under
  `"raise"` without being declared, and are excluded from the error's
  accepted list — none of them is a misspelling of a field, and offering
  `factory` as an answer to a question about a connection field helps
  nobody. `class` and `factory` are alternatives rather than neighbours: the
  object builder chooses between them in a single condition and pops
  whichever it finds, so a config written either way reaches `from_dict` in
  the same state. `name` is an ordinary word, so tolerating it leaves a
  residual hole on the direct-call path; the alternative would reject the
  documented resource-list shape that writes `name:` beside `backend:`,
  which is the worse trade.

- **A misdeclared class-level policy attribute is now refused at class
  definition.** `__init_subclass__` already enforced a floor on
  `_MAX_REDACT_DEPTH`; that check generalizes to `_UNKNOWN_KEYS`,
  `_INPUT_KEYS`, `_SENSITIVE_FIELDS` and `_polymorphic_fields`, which share
  its failure mode. Each is consumed directly enough — a bare `==`, a
  `frozenset` union, an `in` test — that a wrong shape means something else
  rather than raising:

  - `_UNKNOWN_KEYS = "Raise"` compares unequal to `"raise"` and so selected
    the lenient policy, in a class that read as opted in to the strict one.
  - `str` is iterable, so `_INPUT_KEYS = "connection_string"` unioned in ten
    single characters, accepted each of them, and still rejected the alias
    it was written to declare. `_SENSITIVE_FIELDS` failed the same way, and
    there it reduced the interior redaction set to single letters while
    turning the field-name test into a substring match.
  - Omitting `ClassVar` makes the dataclass decorator treat any of them as a
    *field*, which then appears in `fields()`, in `to_dict()`, and in the
    accepted-key list of the very errors the policy produces.

  Validated at runtime rather than left to the type checker, for the reason
  `_MAX_REDACT_DEPTH` already was: the subclasses that matter are
  consumers', and a library cannot assume its consumers run mypy.

- **`safe_eval_validate(expression, *, restrict_builtins=True)`** — the
  static pass `safe_eval` runs before it evaluates anything, as a callable.
  Returns the reason the expression would be refused, or `None` if
  `safe_eval` would proceed to evaluation. `safe_eval` now calls it, so
  there is one implementation and the two answers cannot drift.

  The contract is definitional — *what `safe_eval` refuses* — rather than an
  enumerated rule list, so tightening a rule later tightens both together.
  The six rules it reports are empty, multiline, syntax error, dunder
  attribute access, `.format()` / `.format_map()`, and dunder name; the last
  four are the AST pass, which `restrict_builtins=False` skips.

  A refusal and a runtime failure both arrive as `success=False` with an
  unstructured `error`, so a caller holding only an `ExpressionResult`
  cannot tell "this will never run" from "not satisfied yet". That mattered:
  a config-authored condition the engine refuses degrades to the caller's
  `default`, which for a wizard transition is `False` — indistinguishable
  from a condition that is simply not met, so the stage never fires and
  nothing reports why. The check is now available *before* the expression is
  ever evaluated, which is where an author can still act on it.

  `None` is not a safety review. It does not check that the expression is
  free of side effects — `safe_eval` blocks assignment but permits mutation
  by method call — nor that names resolve.

  It never raises. `safe_eval` degrades a bad input to `success=False`
  rather than raising, and the pre-check mirrors that boundary, so a
  consumer looping over config-loaded conditions does not have to guard the
  pre-check it added in order to avoid guarding evaluation — an unquoted
  YAML scalar (`condition: true`) arrives as a `bool` and is reported as a
  reason like any other.

### Fixed

- **`safe_eval`'s `return` prefix is a token test.** It prepends `return`
  unless the expression already *is* a return statement, and decided that
  with `startswith("return")` — a substring test that also matches any
  identifier merely beginning with those characters. `returned_value > 1`
  and `return_code == 0` were therefore left unwrapped, so the generated
  body was a bare expression statement, `_fn()` returned `None`, and
  `coerce_bool=True` turned it into `False`.

  The failure was silent in the worst way: `success` was `True` and `error`
  was `None`, so no caller logged anything. A wizard transition guarded by
  such a condition evaluated `False` on every turn, forever, with a clean
  log. The test is now on the `return` token, so `return x`, `return(x)` and
  a bare `return` are still recognised as statements while `returned_value`,
  `return_code`, `returns` and `returning` are evaluated as expressions.

### Changed

- **`safe_eval` and `safe_eval_value` accept any `Mapping` as `scope`**,
  widened from `dict[str, Any] | None`. The merge into the execution globals
  never needed a `dict`, so a caller holding a read-only mapping — a
  `MappingProxyType` over shared state, say — no longer has to copy it to
  satisfy the annotation.

## v3.0.0 - 2026-08-19

### Added

- **`FileLock`** (`dataknobs_common.locks`) — a synchronous, path-keyed
  advisory lock on a single file, for guarding blocking disk I/O that
  has already been pushed off the event loop. It is **not** an
  implementation of `DistributedLock`, which is async and keyed by an
  opaque name; the two are not interchangeable, and the guide says which
  to reach for.

  Exclusion covers every overlapping holder, which needs two mechanisms
  rather than one. Across processes it is `fcntl.lockf` (POSIX) or
  `msvcrt.locking` (Windows) on a sibling `<path>.lock`. Within one
  process it is a `threading.Lock` per lockfile — POSIX record locks are
  owned by the *process*, so without that half a second thread of the
  same interpreter is granted a lock the first already holds, and two
  instances in one process get no exclusion at all.

  Both halves key off the file rather than the string naming it. The
  lockfile is a sibling of the *resolved* target, so a symlink and its
  target share one lock; the mutex is keyed by that lockfile's
  `(st_dev, st_ino)`, so hard links and case-insensitive volumes do too.

  The `.lock` file is left in place on release, deliberately: release
  hands the lock to a blocked waiter holding a now-nameless inode, and
  unlinking there lets the next `acquire` create a fresh inode and lock
  that instead. Because it is permanent it is never truncated, and it
  is created `0o666` before umask so one uid's lockfile stays openable
  by another that can write the directory.

  The descriptor is left open too, and for a sharper reason: closing
  any descriptor referring to a file releases every record lock the
  process holds on it, whatever descriptor took them. One descriptor
  per lockfile inode is therefore owned by a process-wide registry
  rather than by a `FileLock`, opened once and never closed, and
  release is `LOCK_UN` on it. A handle per instance would mean a
  *refused* acquire released a lock another thread was holding.

  `acquire()` blocks without bound by default and returns `True`;
  `FileLock(path, timeout=...)` bounds the wait, returning `False`
  instead, and the context-manager form raises `TimeoutError` rather
  than running its body unlocked. A bound is worth setting on the
  shared `asyncio.to_thread` executor, where an unbounded wait parks a
  pooled worker for as long as the holder runs.

  The registry is reset in a forked child, where an inherited mutex is
  locked by a thread that no longer exists; the inherited descriptors
  are closed there too, which is safe exactly because a fork inherits
  no record locks, and necessary so that one of them cannot later
  release a lock the child takes.

  Advisory and local-filesystem only. Holding the lock needs
  create-or-write permission on the target's directory even to read
  under it, so a read path on a read-only mount should degrade to an
  unlocked read — there is no writer to exclude where nothing can be
  published. Not reentrant: one thread acquiring twice deadlocks, which
  differs from a bare `fcntl` lock only because `fcntl` grants the
  owning process a lock it already holds.

- **`PluginRegistry.is_known()`** — whether the registry recognises a name
  at all, which is the larger set once `declare_unavailable` is in use.
  `is_registered()` answers "can I build this?"; the two differ exactly
  over the plugins whose driver is missing. Callers distinguishing a typo
  from an uninstalled backend were reaching for `get_metadata()` and
  testing it for truth, which answers a different question and gets it
  wrong for a plugin declared without any metadata — reporting it as a
  misspelling, the one thing the declaration exists to prevent.

- **`PluginRegistry.load_declared_type()`** and
  **`declare_unavailable(type_loader=...)`** — the class of a plugin that
  cannot be created here, imported on demand, for a caller that wants to
  *read* something off it rather than build it. Deliberately not a
  factory: `is_registered()` has to keep meaning "creatable". Whether the
  class is reachable is discovered rather than assumed — a plugin guarding
  its optional driver behind a module-level flag imports without it, one
  importing the driver at top level does not, and the second case returns
  `None` instead of propagating. Without this, a validator wanting a typed
  schema off an uninstallable backend had to keep its own second
  name-to-class table, which is the drift the registry exists to prevent.

- **`PluginRegistry.declare_unavailable()`** — record a plugin the registry
  knows of but cannot create. A plugin behind an optional dependency has
  three states, not two: creatable, absent because the dependency is
  missing, and absent because the name is a typo. A registry holding only
  factories conflates the last two, so the one question worth asking about
  an uninstalled plugin — what would I install? — had no answer, because
  the metadata carrying it went unregistered along with the factory.

  A declared key keeps its metadata reachable through `get_metadata()`
  while `is_registered()` and `list_keys()` go on meaning *creatable*, so
  nothing that asks what it can build sees a plugin it cannot. `create()`
  raises the declared reason rather than reporting the name as unknown.
  `register()` on the same key clears the mark, so the order of the two
  calls does not decide the outcome, and `unregister()` drops a declared
  key as readily as a registered one — both are things the registry knows,
  so both are things it can be told to forget.

  `aliases=` withdraws a plugin's other spellings with it and points them
  at its metadata. `get_metadata(follow_alias=True)` groups by shared
  factory, and an unavailable plugin has none — so without this the one
  state in which `requires_install` is ever read was the one state in which
  an alias could not reach it, and a caller had to copy the metadata dict
  under every spelling to compensate.

- **`PluginRegistry.list_canonical_keys()`** — registered keys with aliases
  collapsed, one name per plugin. `list_keys()` reports every accepted
  spelling, which is right for the lookup it serves and wrong for a list
  shown to someone choosing between plugins. Keys sharing a factory form one
  group, reported under the key carrying metadata.

- **`PluginRegistry.list_known_keys()`** — every key the registry knows,
  creatable or not.

- **`PluginRegistry.get_metadata(key, follow_alias=True)`** — answer for a
  key that carries no metadata of its own by resolving to one that shares
  its factory. An alias is registered without metadata, so asking about it
  returned `{}` while every other question about it answered for the
  canonical name. Opt-in; the default keeps the historical shape.

- **`PluginRegistry(default_warning=...)`** — what a registry's fallback
  costs, logged at WARNING when the routing key was absent from config and
  `config_key_default` supplied it. A registry whose default has
  consequences should say what they are, because a generic sentence cannot:
  the three that ship with one — a lock every process holds at once, a bus
  whose events reach nobody, a rate limit enforced N times over — each say
  their own.

  Leaving it unset is the other half of the decision, not the absence of
  one. Six registries here and in the packages above default to the
  *recommended* answer — `simple` reasoning, `buffer` memory, `rag`
  knowledge, `markdown_tree` chunking, `mapping` and `null` resolution —
  and every documented config for those omits the key on purpose. Their
  fallback is recorded at DEBUG, so the provenance is still there without
  a warning fired on correct usage, per turn, drowning the three that mean
  something.

- **`requires_real_postgres`, `requires_real_postgres_sync`,
  `requires_real_elasticsearch`, `requires_real_s3` — a service gate that tests
  the three terms a behavioural suite actually depends on.** The existing
  `requires_postgres` / `requires_elasticsearch` markers test one: did the
  server answer a probe. That is right for a suite that only needs the service
  up, and wrong for one that exercises it, which also needs the run to have
  opted in and the driver to be installed. Gating on the opt-in variable alone
  — the shape hand-rolled across suites for years — turns a *down* server into
  a wall of connection errors where a skip naming the cause is the honest
  answer, and turns a missing optional driver into a test failure rather than
  an absent dependency.

  Postgres carries two markers because the driver is the term that differs
  between a sync and an async suite (`psycopg2` vs `asyncpg`), and a gate
  should name the one its suite needs; a module exercising both takes both.
  The reason string is derived from the same three terms the condition tests,
  so it cannot drift into describing a gate other than the one that fired.

- **`must_skip_real_service(opt_in_var=…, reachable=…, package=…)`** — the
  predicate behind that family, split out so the four markers share one
  definition of "real service available" rather than four copies, and so the
  condition is reachable from a test. Each marker is a module-level constant
  evaluated once at import, which leaves the predicate the only part a test can
  drive with an environment of its own.

- **`safe_segment` — the second question a composed name has to answer.**
  `safe_join` asks *may this name address here?*; this asks *is this name one
  segment?* They are not interchangeable, and reading one as the other hides a
  whole class of defect: an identifier interpolated into a layout that has
  literal segments of its own (`{domain}/content/`, `tenants/{tenant}/_state/`)
  occupies exactly one slot, and a separator inside it occupies several while
  never leaving the base — so containment passes and the composed key lands in
  a neighbour's slot. On a key-string store nothing traverses at all, so there
  is no path there to contain; the failure is namespace *merge*. Raises
  `SegmentEscapeError`, a `PathEscapeError` subclass (and so still a
  `ValueError`), so one `except` clause covers both refusals.

- **`PathAnchor` — a boundary that stays fixed while the position inside it
  moves.** For a loader that follows references from file to file (an
  `$include` chain, a wizard subflow naming another wizard), the base a name
  *resolves* against and the boundary it may not *leave* are two different
  things. Conflating them breaks one of two ways: bounding each hop to its own
  file's directory refuses `sub/frag.yaml` naming `../shared.yaml`, which is
  inside the tree and is how a shared-fragment directory is spelled; bounding
  to the outermost base but resolving from it changes what every nested name
  means.

  `PathAnchor(root, rel_base)` keeps the two apart. `anchored_at(entry, root)`
  and `rooted_at(directory, root)` fix the tree at the start of a load — `root`
  defaults to the entry's own directory, and one that does not contain the
  entry is refused rather than silently reinterpreted. `resolve(*parts, ...)`
  composes from the current position and bounds against the root;
  `descend(*parts)` moves the position to a referenced file's directory and
  carries the same root.

  The pair's invariant — the position is inside the root — is enforced on
  construction rather than resting on call order, so `descend` refuses at the
  hop that left the tree. `resolve` bounds what it returns, but `base` is a
  plain join and is the accessor a caller reaches for first; an unchecked
  position would hand out a path that `open()` resolves outside the tree with
  nothing on the way having looked. An absolute position inside the root is
  re-expressed relative to it, so two spellings of one directory are one
  anchor, and `root` is coerced to `Path`.

  Extracted rather than written twice: two loaders in two packages needed the
  same threading, which is the shape that produced `safe_join_or_raise` — four
  hand-written copies of one adapter — one release earlier.

- **`safe_join(base, *parts)` — compose a path from untrusted parts without
  leaving a base directory.** Returns the joined path with `.` and `..`
  segments collapsed, or `None` when it addresses anything outside `base`.
  Turning a *name* into a *location* is a recurring shape here — a config
  name, a domain id, a resource path — and it was being written out
  independently at each site, so this is now the one implementation the tree
  shares.

  It rejects both spellings of an escape, which is the point of having one:
  a `..` segment that walks out (including `sub/../../x`, which no
  single-segment check sees) **and** an absolute part, because
  `Path("/base") / "/etc/passwd"` evaluates to `/etc/passwd` — the base is
  discarded, silently. A guard that stops at `..` leaves that open.

  Containment is judged lexically, so no filesystem call is made: the guard
  is safe on an event loop and works on a path that does not exist yet,
  which is the case whenever the composed path is about to be written. The
  consequence, stated in the docstring rather than left to be discovered: a
  symlink is not followed, so a symlink inside `base` is contained
  (deliberately — a Kubernetes ConfigMap mount is built out of them), and a
  write that must not be redirected still wants a `Path.resolve()` check of
  its own, off the loop.

- **`safe_join_or_raise(...)` and `PathEscapeError` — the same check with the
  refusal spelled as an exception.** `safe_join`'s `None` has to become an
  error at almost every call site, and each site was writing that adapter by
  hand: four of them across this repo, raising three different exception
  types and wording one refusal four ways. A consumer could not write one
  `except` for one condition.

  `safe_join_or_raise(base, *parts, what=..., outside=...)` returns the
  joined path or raises `PathEscapeError`, which subclasses `ValueError` —
  so the sites that raised a bare `ValueError` stay catchable exactly as
  before, and code that needs to tell "your name addressed outside" from an
  unrelated `ValueError` on the same call now can. That distinction is not
  hypothetical: `pydantic.ValidationError` is also a `ValueError`, and a
  test in this repo went green against unguarded code because of it.

  Prefer it over the sentinel form. `safe_join` keeps its two remaining
  callers, for two different reasons. `find_config_file` weighs every
  extension before deciding, so a refusal there is one outcome among
  several rather than a failure. The knowledge tools compose inline, in
  the same frame that returns the tool's structured
  `{"success": False, ...}`, so the sentinel is read where it is produced.
  Contrast the config tool, which does raise-and-catch: its composition
  happens several frames down, inside `_persist_config` and `finalize` and
  behind `asyncio.to_thread`, where no sentinel can be threaded back. The
  rule is not "exceptions everywhere" — it is that a refusal crossing a
  frame boundary has to be an exception, and one type of exception.

- **`validate_tenant_id(tenant_id)` is exported.** The reference
  `TenantContext` impls call it from `__post_init__`, but the module invites
  consumers to write their own impl and nothing runs `__post_init__` on a
  class this module never sees. A consumer following that invitation would
  have accepted a structured id and merged two tenants' namespaces, with no
  supported way to opt into the check. The Protocol's `tenant_id` docstring
  now states the requirement and names the function.

- **`ollama_env_params()`, `list_ollama_models()` and `wait_for_ollama()` in
  `dataknobs_common.testing`.** `ollama_env_params()` is the single definition
  of where the test Ollama lives — the counterpart to `postgres_env_params()` —
  returning `{"host", "port"}` resolved from `$OLLAMA_HOST` / `$OLLAMA_PORT`.
  Every Ollama probe now resolves through it, so a fixture that wraps it and a
  marker that gates on it cannot disagree about which server they mean.
  `list_ollama_models()` returns the installed model names for a fixture that
  picks among them; `wait_for_ollama()` blocks until the service answers and
  otherwise raises `ConnectionError` naming the endpoint it tried, so a probe
  aimed at the wrong host does not read as "Ollama is down".

### Fixed

- **A populator that replaced the default factory before failing kept the
  replacement.** `_ensure_initialized` rolls back so a retry starts clean,
  but its snapshot was written as "every dict" and `_default_factory` is
  not one — `set_default_factory()` is public and a populator holds the
  registry. An abandoned run's default therefore survived, and the next
  `create()` for an unregistered key silently succeeded off it. The
  invariant is now stated as *state* rather than as dicts, which is what
  had already been got wrong once when `_unavailable` was added.

- **`unregister()` stranded the aliases of a withdrawn plugin.** An
  unavailable alias carries no metadata of its own — it answers through
  the canonical key, whose metadata `unregister()` removes. Dropping only
  the named spelling left the aliases in `list_known_keys()`, answering
  `{}` to the `requires_install` question that is the whole reason a
  withdrawn plugin stays visible. They are now withdrawn with it; an alias
  unregistered on its own still drops only itself.

- **A literal `%` in `default_warning` raised inside `logging`.** The text
  is interpolated lazily against a dict, so `"costs 50% of throughput"` is
  a malformed format spec — failing at the first fallback, on the branch
  nobody exercises, in a traceback naming neither the registry nor the
  text. It is now rejected when the registry is constructed, with a
  message naming the registry, the placeholders and the `%%` escape.

- **The Ollama probes ask the service, not this machine.**
  `is_ollama_available()` and `is_ollama_model_available()` shelled out to the
  local `ollama` CLI and took no host or port, so no caller could aim them and
  a process without the binary on `PATH` reported the service down while a
  reachable server answered on the configured endpoint — a silent skip of every
  `requires_ollama` test rather than a failure anyone would notice. Both now
  probe `GET /api/tags` over HTTP (standard library only) and take `host` /
  `port`, matching the four sibling probes in the same module.

- **`is_ollama_model_available` matches model names, not table text.** It
  substring-searched the rendered `ollama list` output, in which every column
  was as matchable as the name: a request for `mistral` was satisfied by an
  installed `mistral-small`, and requests for `latest`, `GB` and the table's
  own `NAME` header all reported available. Matching is now against the names
  `/api/tags` reports — an untagged request accepts any tag of that model
  (`gemma3` ← `gemma3:1b`) and nothing else (`gemma3` ↚ `gemma3-uncensored`),
  and a request naming a tag must match it exactly.

- **`$OLLAMA_HOST` is understood in all three of its forms.** It is Ollama's
  own variable and is written `http://host:port`, `host:port` or as a bare
  hostname. Only the last was handled, so the URL form — which this repo's own
  service scripts default it to — was pasted in where a hostname belonged and
  produced `http://http://host:port:11434/api/tags`: a probe that failed to
  connect while looking exactly like a service that was simply down.
  `$OLLAMA_PORT` is the more specific statement and overrides a port carried in
  `$OLLAMA_HOST`.

- **Service probes read a bounded response body.** A probe reads from whatever
  endpoint the environment names, and an unbounded read there turned a
  misdirected variable into a hang — the probe never answers, so the suite it
  gates neither runs nor skips. The Ollama probes and the LocalStack health
  probe now cap the body at 1 MiB, far above any real one, and treat anything
  larger as a failed probe.

- **`is_ollama_model_usable` resolves its endpoint like everything else.** Its
  `host` / `port` defaults were hardcoded to `localhost:11434`, so with
  `$OLLAMA_HOST` set the availability check reported the service down while the
  readiness canary reported a model on it ready — one process, two answers
  about one service.

### Changed

- **`PluginRegistry.create()` reports a routing key it supplied itself.** It
  read `config[config_key]` with `config_key_default` as the fallback and
  logged nothing at any level, so a config that named no backend and one
  that named the default produced the same object with no way to tell them
  apart. Ten registries share the construct. Three of them default to
  `memory`, where the in-process variant is not a smaller version of the
  real thing but a different thing that fails silently: `create_lock({})`
  returned a lock every process holds at once, `create_rate_limiter` a limit
  enforced once per process rather than once overall, and
  `create_event_bus({})` a bus whose events reach nobody. Each of those
  three now says what its own default costs. An explicitly named backend is
  unchanged and silent.

- **`PluginRegistry.get_metadata()` returns a deep copy.** It copied only
  the top level, so a nested value — a `config_options` dict, say — was the
  live registry entry, and a caller reading and editing one changed what
  every later caller saw.

- **The Ollama probes and markers take `host` / `port`.**
  `is_ollama_available(host=None, port=None, *, timeout=2.0)`,
  `is_ollama_model_available(model_name, host=None, port=None, *,
  timeout=5.0)`, `requires_ollama_model(model_name, *, host=None, port=None)`
  and `requires_ollama_usable_model(model_name, *, host=None, port=None)`.
  Existing calls are unaffected; `None` now means "resolve from the
  environment" where `is_ollama_model_usable` previously meant `localhost`.

- **`validate_tenant_id` is now `safe_segment` under a different name.** Same
  rule, same rejections, same `ValueError` — it raises `SegmentEscapeError`
  now, which is one — so no caller changes. What moved is where the rule lives:
  `tenant_id` was never the only identifier that has to occupy one slot, and
  keeping a private copy of the check beside one of them is how the others went
  unchecked. Its docstring also carried a claim that turned out to be wrong in
  both halves — that `domain_id` is "deliberately not checked" because it
  "legitimately names a subdirectory (`team/alpha`)" — and now records what
  actually happens to a nested domain instead.

- **`ConfigPathEscapeError` also subclasses `PathEscapeError`.** It keeps
  `ConfigLoadError`, so catching "this config would not load" is unchanged;
  the second base makes it the same refusal every other composing site
  raises, so one `except PathEscapeError` reaches all of them. Purely
  additive — nothing that caught it before stops catching it.

### Security

- **`safe_join` accepted a NUL inside a path part.** A NUL terminates the
  string inside the C library, so `a\x00b.yaml` addresses `a` — the name the
  guard measured is not the one the kernel would see. Nothing was
  exploitable through it (`open()` raises its own `ValueError` for an
  embedded NUL, and `Path.exists()` answers `False`), but the refusal
  arrived from a different place as a different type than every other
  rejection of a bad name. It is now refused by the guard, so one kind of
  bad name produces one kind of error from one place.

- **A `tenant_id` containing a path separator merged two tenants' state.**
  The tenant contexts accepted any non-empty string and interpolated it into
  `state_key_prefix()` as `"tenants/{tenant_id}/_state/"` — a *structured*
  key namespace that three kinds of backend consume, and a separator inside
  the one segment whose job is isolation broke each of them differently. On
  a filesystem backend the OS resolved `..`, so a tenant's state write left
  the backend's base directory. On a key-string backend (an S3 object-key
  prefix, an in-memory dict key) nothing resolved — but the prefix is
  concatenated with `domain_id`, so `(tenant="acme", domain="proj/_state/x")`
  and `(tenant="acme/_state/proj", domain="x")` produced the *same* state
  key and the second tenant read the first's ingest state. No traversal is
  involved in that one; the namespaces simply merge, which is why bounding
  the composition at the filesystem backend could not have caught it.

  `BoundTenantContext`, `PrefixedTenantContext` and
  `SharedCorpusTenantContext` now reject a `tenant_id` that is empty, is a
  bare `.` or `..`, or contains `/`, `\` or NUL — at construction, so every
  backend inherits the check, and `create_tenant_context` /
  `tenant_context_from_env` raise for it too. `domain_id` is not checked
  here, because at this layer it is not one invariant: it is a path
  segment where it reaches a knowledge-base layout — and the knowledge
  backends do refuse a structured one — but a hash input in
  `dataknobs_data.user.store`, where a separator is structurally safe.
  The composing site decides.

  **This is a breaking change for a deployment whose `tenant_id` contains a
  separator** — construction now raises `ValueError` where it previously
  succeeded. Such a deployment currently has two tenants able to share a
  state namespace, so failing at construction is the intent; the migration
  is to use a flat tenant identifier and, where a nested convention is
  genuinely wanted, express it through `PrefixedTenantContext`'s
  `prefix_pattern`, which remains free-form.

  One caveat on that migration, now stated on the class: a pattern chooses
  its own delimiter, and this check cannot know what it is. A pattern of
  `"legacy/{tenant_id}-{domain_id}/"` gives `legacy/acme-x-y/` for both
  `(tenant="acme", domain="x-y")` and `(tenant="acme-x", domain="y")` —
  the same namespace merge, reached without a separator and with two ids
  that both validate. Choose a delimiter your tenant ids cannot contain,
  or give `{tenant_id}` its own path segment.

- **`find_config_file` let a config name address a file outside the
  directory it was given.** The name was joined to `config_dir` and probed
  with no containment check at all, so `../../etc/secrets` read outside the
  search directory and an absolute name discarded `config_dir` entirely.
  Both are now rejected before any file is probed — an escaping name fails
  the same way whether or not the file it names exists, so the guard is not
  also an existence oracle — and the failure is a new
  `ConfigPathEscapeError` (a `ConfigLoadError`, so a consumer already
  catching the base type and re-raising as its own class keeps its error
  surface).

  A name that addresses a *subdirectory* (`domains/child`) is still
  contained and still resolves: that is how a deployment expresses a layout
  convention, and bounding the name is not the same as flattening it.

  The path returned is the one the guard approved, with its `.` and `..`
  segments collapsed, so what was validated is what gets opened. Probing the
  name as written would not be equivalent: a symlinked subdirectory inside
  `config_dir` — the ConfigMap-mount arrangement this guard deliberately
  supports — plus a `..` in the name resolves through the link's target and
  lands outside `config_dir`, on a name the lexical check read as inside it.
  The visible consequence for a contained name is that `sub/../x` now
  resolves to `x` without `sub` having to exist.

  Why this is more than a caller passing its own literal: the name reaching
  this helper is frequently not one. It can be an `extends:` value read out
  of a config file, an environment name read from the process environment,
  or the output of a consumer-supplied name resolver. Pass
  `allow_outside=True` to opt a call back out — an escaping name is then
  logged at WARNING and probed anyway, so a deployment that needs the old
  behaviour has one argument to reach for and the bypass is visible in its
  logs rather than silent.

## v2.0.0 - 2026-08-11

### Added

- **`dotted_path(target)` — the inverse of `resolve_dotted`.** Spells the
  `"module.path:name"` reference for a class or module-level function, for the
  caller holding the object and needing the string: a test building a config
  block that names a class, a generator emitting a declaration, an error
  message quoting the reference a consumer would have to write. Exported from
  the package root beside the resolver family.

  It refuses what `resolve_dotted` could not read back — a nested
  `__qualname__` (`Outer.Inner`, or a closure's `f.<locals>.g`), a bracketed
  placeholder where a name should be (`<lambda>`, `<listcomp>`), a `__main__`
  target, and an object carrying no module metadata. Failing there names the
  object; failing at resolution time would name only the string.

  Prefer it to writing the path out. A literal that disagrees with the object
  does not fail the way a typo does: it names a real module reachable under a
  second name, so the import succeeds and yields a *second* class object,
  identical except in identity. Every `isinstance` against the locally
  imported one then fails while every behavioural assertion keeps passing.

- **`dataknobs_common.testing.declare_import_root(anchor)` — state a test
  tree's import root.** A suite sharing scaffolding between modules imports it
  by bare name, which resolves only because pytest's `prepend` import mode
  inserts each collected file's directory onto `sys.path` as a side effect of
  collecting it. Under `importlib` it does not, so the import mode is
  load-bearing for code that never mentions it. Called from a `conftest.py`
  with `__file__`, this declares the directory instead, and the declaration
  holds under either mode and every invocation.

  Idempotent: re-declaring the same root, by any spelling that resolves to it,
  does not grow `sys.path`. A root that does not exist raises `ValueError` —
  `sys.path` accepts a nonexistent entry silently, so a typo'd anchor would
  otherwise leave every import it was meant to enable failing while the
  declaration itself read as correct. See the
  [testing guide](https://kbs-labs.github.io/dataknobs/packages/common/testing/#declaring-a-test-import-root).

- **`dataknobs_common.imports` — one dotted-path resolver family.**
  `resolve_dotted` imports a module and returns one attribute of it;
  `resolve_callable` and `resolve_class` add a shape check;
  `resolve_optional_callable` is the `None`-tolerant lift for a config block
  whose callable references are optional. All four are exported from the
  package root, along with the `ClassConstraint` type alias.

  Both `module.path:name` and `module.path.name` are accepted, everywhere.
  Exactly one attribute lookup is performed — `module:Outer.Inner` is not
  supported.

  **`resolve_class` returns the class, not an instance**, so the caller
  constructs. That makes validate-before-instantiate the only order the
  function can express: a resolver returning an instance must construct the
  target before it can check it, so a mistyped path runs an unrelated class's
  `__init__` — arbitrary code, with whatever side effects it has — before
  being rejected.

  Its `base` parameter is typed `ClassConstraint[T]` rather than `type[T]`,
  because mypy reads `type[T]` as instantiable and rejects an abstract class
  or a protocol there — which is every useful argument, since a constraint
  nobody can subclass constrains nothing. The alias is exported so that code
  wrapping `resolve_class` can annotate its own parameter the same way instead
  of reaching for `# type: ignore[type-abstract]`.

  Resolving a dotted path **imports and executes** the target module. See the
  [guide](https://kbs-labs.github.io/dataknobs/packages/common/dotted-paths/)
  for the trust boundary that implies, and why `resolve_class` is only a
  *partial* mitigation.

- **`DottedPathError` and `DottedPathTypeError`** (`dataknobs_common.exceptions`)
  — the family's two error types, plus the `DottedPathReason` vocabulary
  (`malformed`, `module_not_found`, `import_failed`, `attribute_not_found`,
  `not_callable`) carried on `DottedPathError.reason`, following
  `PackResolutionError`'s shape.

  `module_not_found` and `import_failed` are separate members because they
  want opposite responses: the first means something is **not installed**
  (the target, an ancestor package, or one of its own top-level imports —
  the optional-dependency condition), the second means code **was** found
  and raised while executing. A caller skipping absent optional
  dependencies must not also skip a module that is installed and broken.

  Both can arise at either of two execution points. Reading the attribute is
  the second one: a module-level `__getattr__` (PEP 562) runs on first
  access, which is how a lazy export defers an optional dependency —
  `dataknobs_common.events` does this for `SqsEventBus`. On a base install
  without `aioboto3`, resolving `dataknobs_common.events:SqsEventBus` fails
  at the attribute rather than at the import, and still arrives as a
  `DottedPathError` a caller's `optional: true` can cover.

  Both subclass `ConfigurationError`, so an existing `except ConfigurationError`
  keeps working. They are deliberately **siblings, not parent and child**: the
  obvious lenient handler — `except DottedPathError: if optional: return None`
  — must not swallow a shape mismatch, which is never optional. As siblings it
  cannot match one, so the contract holds by construction rather than by
  remembering to order the `except` clauses.

  Messages are bounded: they name the reference and the *type* of the
  underlying failure, and the underlying exception's text travels on
  `__cause__`. Importing a module executes it, so that text is arbitrary — and
  these errors are rendered to HTTP clients by surfaces that map
  `ConfigurationError` to a status.

- **`assert_no_ad_hoc_dotted_import`** (`dataknobs_common.testing`) — a source
  guard that fails when `importlib.import_module` (or `__import__`,
  `pkgutil.resolve_name`, `pydoc.locate`) is called outside
  `dataknobs_common.imports`. The companion to an agreement test, and not a
  substitute for one: an agreement table catches drift between the sites it
  lists and cannot notice a copy nobody adds to it; this catches the new copy
  the day it is written and cannot notice an adopted site drifting.

  `allow=` exempts a reviewed site by `"<path-suffix>:<lineno>"`. **An entry
  matching nothing is an error** — a suppression whose site moved is a hole,
  and a silent one reads as a clean scan.

- **`assert_no_broad_except_in_error_text`** (`dataknobs_common.testing`) —
  a source guard that fails when a broad `except ... as exc` reaches a `raise`
  of a named error type whose message interpolates `exc`. The text of an
  exception caught by `except Exception` comes from whatever ran in the `try`,
  including consumer code, so it can carry a connection URL or a credential —
  and several of these types are rendered at an HTTP boundary by the
  `dataknobs-bots` API layer.

  It flags **any read of the caught name it cannot prove is a class name**.
  `type(exc).__name__`, `exc.__class__.__name__`, and `isinstance(exc, X)` are
  safe; everything else is a finding, including the forms that are not an
  f-string at all — `str(exc)`, `%`-formatting, `.format()`, concatenation,
  `exc.args[0]`, passing it to a helper — and including an intermediate
  variable, since `msg = f"...{exc}"` followed by `raise X(msg)` discloses
  exactly as much as interpolating at the raise. Keyword arguments are scanned
  as well as positional, because `context=` is returned to the caller for
  several of these types. `raise ... from exc` is never flagged: that is where
  the original is supposed to go.

  Failing closed is the point. Recognising an enumerated list of dangerous
  shapes means the shape nobody thought of reports green, which is worse than
  no guard because it also reports green over the shapes that *were* thought
  of and then written differently.

  `error_names` defaults are available as `GUARDED_ERROR_NAMES` — derived from
  `dataknobs_common.exceptions` at import rather than listed, so a new shared
  exception is guarded the day it is added. Reports every site in one failure.
  `ignore={"pkg/module.py:120"}` exempts a site reviewed and judged bounded,
  matched on a path-component boundary; an ignore entry that matches nothing
  is itself an error, since a suppression whose site moved is a hole that
  reads as a clean scan. `unbounded_types=` widens what counts as a broad
  catch — `ImportError` is the case that motivated it, since its text carries
  an absolute filesystem path.

### Security

- **`PluginRegistry` no longer relays a factory's failure text.** A plugin
  factory builds a backend — a database, an event bus, an LLM client — from
  deployment config, so the exception it raises is a driver's or an SDK's and
  can carry the connection URL it was handed. All four `create`/`get` paths
  wrapped it into the message. They now name the key and the exception type,
  with the original on `__cause__`.

  The type-validation failure was extracted to a shared `_check_validate_type`
  while doing it, and raises directly rather than through the same wrap. Its
  message is authored here and names two class names, so it is bounded by
  construction — flattening it to `(TypeError)` would have left a caller unable
  to tell a factory that *failed* from one that returned the wrong thing. Four
  inline copies is why correcting the wrap once would otherwise have had to be
  done four times.

- **`serialize()` / `deserialize()` no longer echo the object's failure text —
  or the payload.** `to_dict()` / `from_dict()` are the object's own code, so
  their text is whatever their dependencies say. `deserialize` additionally put
  the entire input `data` in `context`: the whole document being decoded,
  echoed back into the error about failing to decode it.

- **A failing custom pack reducer no longer has its message interpolated into
  the `ConfigurationError` that wraps it.** The reducer is consumer code, the
  wrap catches `Exception`, and what a reducer folds *is* config — so a
  failure quoting the value it choked on quoted a config value. That error is
  rendered at the HTTP boundary by the `dataknobs-bots` API layer.

  The message now names the field, the packs being folded, and the exception
  type; the original travels on `__cause__`.

### Fixed

- **`PostgresEventBus.from_config` and `PostgresAdvisoryLock.from_config`
  raised `TypeError` when handed an injected collaborator.** Both overrides had
  narrowed the base signature by dropping `**components`, leaving these two the
  only members of the `StructuredConfigConsumer` family that could not receive
  one — including from a registry factory forwarding it. Both now accept and
  forward collaborators exactly as the base method does.

- **A `SyncLoopBridge.close()` that raised deadlocked every later
  `close()`.** Teardown claimed ownership by setting a closed flag, then
  joined the loop thread, then set the event that concurrent closers wait
  on. Nothing guaranteed that last step ran: any exception in between — a
  `KeyboardInterrupt` during shutdown, a failure inside the loop, the
  blocking detector firing on the join — left the flag claimed and the
  event clear, so every subsequent `close()` waited on it forever. The
  documented idempotence became a permanent hang, and the first caller's
  exception was the only clue. The event is now set on every exit from
  teardown, so the exception reaches the caller that can act on it and the
  waiters are released.

- **`assert_no_leaked_bridge_threads(names=...)` silently disabled itself
  for a one-shot iterable.** `names` is typed `Iterable[str]` and was
  consumed twice — once to sample on entry, once to check on exit. A list
  or frozenset survives that; a generator does not, leaving the exit check
  watching nothing and the guard passing forever. It is now normalized
  once on entry.

### Changed

- `load_yaml_or_json` and `parse_yaml_or_json` declare `dict[str, Any]` when
  `require_dict=True` (the default) and `Any` otherwise, rather than `Any` in
  both cases. The docstrings already described this; stating it as overloads
  means a caller that declares a mapping return no longer has to restate it.

- **`assert_no_broad_except_in_error_text` now treats `ImportError` as
  unbounded by default.** A narrow `except` is not automatically a bounded
  one: an `ImportError`'s own text reads `cannot import name 'X' from 'pkg'
  (/abs/path/site-packages/pkg/__init__.py)`, an absolute filesystem path,
  which is precisely what a not-found error withholds on the grounds that it
  doubles as a map of the server's filesystem. Interpolating it into an error
  type that a boundary renders publishes that path.

  It is a default rather than an opt-in because the reason is a property of
  the exception type, not of the package catching it. `unbounded_types=`
  still names the set, and still **replaces** the default rather than
  extending it — union the default in when adding a type, or pass
  `{"Exception", "BaseException"}` for the previous behaviour.

- **The owned-vs-injected close helpers now log when an owned collaborator
  exposes no way to close it.** Each helper probes exactly one method name
  and skips when it is absent, so reaching for `aclose_if_owned` on a
  plain `close()`-only collaborator closed *nothing* — silently, and a
  worse outcome than either sibling's, since one raises loudly and the
  other at least closes something. Skipping is still correct (a
  collaborator that legitimately needs no teardown must stay holdable),
  but it is now recorded at DEBUG rather than passing in silence. DEBUG
  rather than WARNING because, unlike a misspelled registry key, "no
  teardown method" has a legitimate shape.

### Added

- **`aclose_if_owned`** (`dataknobs_common.lifecycle`, re-exported from the
  top-level namespace) — the third member of the owned-vs-injected close
  guard family, for a collaborator that mirrors the sync/async lifecycle
  pair: a synchronous `close()` alongside an `aclose()` that awaits
  coroutine cleanup the sync form skips. For that shape neither existing
  sibling is correct rather than merely suboptimal — `close_if_owned`
  would `await` a synchronous `close()`'s `None` return and raise
  `TypeError`, while `close_if_owned_sync` would succeed *silently*
  through the lossy half. The selection rows are not disjoint and need not
  be: a collaborator whose `close()` is itself `async` and whose
  `aclose()` merely aliases it is served correctly by either helper. The ownership guard, the `on_error` isolation
  contract, and the set of exceptions never swallowed (`CancelledError`,
  `KeyboardInterrupt`, `SystemExit`) are identical to its siblings; only
  the probed method differs, which is what makes the `hasattr` check the
  discriminator between a dual-method collaborator and a plain one. The
  selection rule is now stated once in the module docstring and in the API
  reference: sync `close()` → `close_if_owned_sync`; async `close()` →
  `close_if_owned`; both, closed from async → `aclose_if_owned`.
  `close_if_owned` is deliberately **not** taught to prefer `aclose` —
  that would change behavior at every shipped call site to serve a case
  none of them has.
- **`assert_no_leaked_bridge_threads`** (`dataknobs_common.testing`), with
  `live_dk_daemon_threads`, `DK_DAEMON_THREAD_NAMES`,
  `DK_SYNC_BRIDGE_THREAD`, and `DK_AITER_PUMP_THREAD` — a context manager
  that fails when the block leaks a dataknobs daemon thread (a
  `SyncLoopBridge` event loop or an `aiter_sync_in_thread` producer). It
  measures a **delta**, so a thread leaked by an unrelated earlier test
  cannot fail a later, well-behaved one and name the wrong culprit. The
  covered names are read from the modules that create them, so a rename
  cannot leave the guard watching for a thread that no longer exists. It
  covers both names deliberately: a bridge-only helper would have
  guaranteed a fresh copy of the idiom the first time anyone needed the
  pump, which is how three near-identical copies came to exist across
  packages.
- **`dataknobs_common.packs`** — ordered, precedence-resolved composition of
  named declaration bundles. A *pack* is a named, frozen, partial
  declaration; a *binding* selects packs for one deployment and may tune
  them; resolution folds the selection — lowest `priority` first — field by
  field, under rules each field declares for itself. `PackSpec` (a frozen
  `StructuredConfig` subclass) is the base a domain package subclasses to
  name its fields, declaring a per-field rule for each in `_COMPOSITION`;
  `PackRegistry` (a `Registry`, since packs are eagerly registered
  declarations rather than lazily-constructed backends) holds specs keyed
  by `spec.name` and provides the pure, synchronous `resolve(bindings)`;
  `PackResolution` carries the applied specs in fold order, the composed
  spec, and any diagnostics. `MergeKind` supplies six built-in rules
  (`LAST_WINS`, `FIRST_WINS`, `UNANIMOUS`, `CONCAT`, `CONCAT_UNIQUE`,
  `MERGE`), and a plain `Reducer` — `(acc, next) -> value` — is accepted
  anywhere a `MergeKind` is, so semantics the vocabulary does not cover
  (recursive merge via `dataknobs_config.inheritance.deep_merge`, which
  matches the signature exactly) are reachable without this package
  depending on `dataknobs-config`. A field from a *pack* participates in the
  fold only when its contributed value differs from that field's declared
  default, so a pack that does not mention a field cannot clobber one that
  does — a spec is a frozen dataclass, so "did not mention this" is only
  inferable from the value. A *binding* body is a partial mapping where
  presence is unambiguous, so naming a field there is itself the
  contribution, including naming one to clear it back to its default;
  presence decides only participation, so a binding still cannot take back a
  `FIRST_WINS` field or disagree with a `UNANIMOUS` one. Declaring the
  exported `UNSET` sentinel as a field's default opts that field out of
  default-comparison, which is how a *pack* contributes a value that happens
  to be the default (at the cost of untouched fields reading back as
  `UNSET`); it is falsy, identity-stable across copy/deepcopy/pickle, and
  worth reaching for only on `LAST_WINS` / `FIRST_WINS` / `UNANIMOUS`.
  Failures split into two deliberately distinct families: authoring bugs (a
  field with no declared rule, a rule for a nonexistent field, a non-meta
  field with no default, a spec class adding fields the registry's class
  cannot compose, a *spec's* value whose shape contradicts its rule, a
  custom reducer that raises) surface as `ConfigurationError`, while
  problems in a *binding* raise `PackResolutionError` carrying a
  machine-readable `reason` — one of `PackResolutionReason`
  (`unknown_pack`, `unknown_binding_key`, `locked_pack_disabled`,
  `field_conflict`, `invalid_binding`). The split
  follows the value's origin rather than its symptom: the same malformed
  value is a programmer error inside a spec and operator input inside a
  binding, so a bad binding value is catchable by `reason` rather than by
  matching prose. Most authoring checks run when the `PackRegistry` is
  constructed or a spec registered; a value's shape and a reducer's
  behavior are only knowable once there is a value, so those run at
  `resolve()`. A registry holds exactly one spec class — registering a
  subclass that adds its own fields is rejected, since the composed result
  is an instance of the registry's class and such a field would have no
  rule and nowhere to land. Non-fatal diagnostics are structured
  `PackWarning`s with a stable `code` — one of `PackWarningCode`
  (`priority_tie` — raised only when tied packs actually contend for a
  field, so the common everything-at-`priority=0` case stays quiet;
  `value_override`; `key_override`; `binding_override_ignored`, for a
  binding key whose declared rule then discarded the binding's value) so a
  deployment can escalate one class of collision without pattern-matching
  prose. Both vocabularies are `str` enums: each member compares equal to
  its plain string and renders as that string when logged, so an escalation
  table may be keyed by either, and each enum is the vocabulary's single
  definition rather than one copy among several. A
  warning's `packs` names the packs that *contributed* to the field's
  current value, so a `FIRST_WINS` value that was discarded does not linger
  in a later warning's source list. The composed shape is independent of how
  many packs contributed — a `CONCAT` / `CONCAT_UNIQUE` field is always a
  `tuple`, a `MERGE` field always a `dict`, even with a single participant.
  `compose_packs` exposes the underlying fold for callers that already hold
  specs in the order they want, and `merge_bindings` layers ordered binding
  mappings (later layers winning per pack and per key), which is what makes
  `locked` load-bearing: a platform baseline can assert a pack a per-tenant
  overlay must not switch off. No module-level singleton is provided — a
  pack binding is a per-deployment decision, and a process-global registry
  would be a multi-tenant hazard. A `code` or `reason` supplied as its
  plain string is normalized to its member, and one that names neither is
  rejected, so what a consumer reads off a warning or an error is always a
  member. `MergeKind`, `UNSET`, `Reducer`,
  `CompositionRule`, `PackSpec`, `PackWarning`, `PackWarningCode`,
  `PackResolution`, `PackResolutionError`, `PackResolutionReason`,
  `compose_packs`, `merge_bindings`, and `PackRegistry` are exported from
  the top-level `dataknobs_common` namespace. See `docs/guides/packs.md`.

## v1.6.3 - 2026-07-29

### Added

- `ConsentRequiredError` in `dataknobs_common.exceptions` (exported from the
  top-level `dataknobs_common` namespace): a fail-closed policy denial raised
  when access is refused because a required consent scope was not granted. A
  top-level `DataknobsError` sibling of `ValidationError` / `NotFoundError` (not
  an `OperationError` — nothing failed; the operation was declined by policy).
  Carries `scope` and optional `user_id` attributes.

## v1.6.2 - 2026-07-27

### Added

- `BoundedLRUCache[K, V]` in `dataknobs_common.bounded_cache` (exported from
  the top-level `dataknobs_common` namespace): a small, access-ordered LRU
  cache for bounding a per-key in-memory cache in a long-running process.
  `max_size: int | None` sets the bound (`None`, the default, never evicts —
  a pure opt-out preserving unbounded behavior); every read (`cache[key]` /
  `cache.get(key)`) and write marks the entry most-recently-used, so eviction
  always targets genuinely cold entries. An optional `on_evict(key, value)`
  hook fires exactly once per *automatic* eviction (never on manual `pop` /
  `del` / `clear`) so a caller can co-drop satellite state keyed by the same
  key. Refcounted `pin(key)` / `unpin(key)` protect an entry from eviction;
  eviction never targets the most-recently-used entry, so a write never
  evicts the entry it just inserted, and when every eligible entry is pinned
  the cache is transiently allowed to exceed `max_size` rather than evict an
  in-flight entry. Removing an entry (`pop` / `del` / `clear`) reclaims its
  pin bookkeeping too, so a pin can never outlive its entry and silently
  guard a later value reusing the key. Lock-free — assumes a single-threaded
  event-loop caller (all mutation, and thus eviction, happens synchronously
  between awaits).
- `is_ollama_model_usable(model_name, *, host, port, prompt, num_predict,
  timeout)` and the `requires_ollama_usable_model(model_name, *, host, port)`
  pytest marker in `dataknobs_common.testing`: a stronger Ollama readiness
  check than `is_ollama_model_available`, which only verifies a model is
  *listed*. The canary sends one trivial, deterministic completion via
  Ollama's `/api/chat` (standard library only — no `requests` dependency) and
  returns `True` only when the model produces non-empty output. A model can be
  installed and loaded yet return empty content — e.g. a reasoning model
  exhausting its token budget on hidden thinking, or a runtime/template
  mismatch after an Ollama upgrade — which passes the "available" check but
  then fails every live assertion with a misleading empty result. Live-model
  test suites should gate on generation, not mere presence, so a broken
  runtime surfaces as one clear signal (or an automatic fall-back to a working
  model) instead of a cascade of cryptic per-assertion failures.

## v1.6.1 - 2026-07-18

### Added

- `StructuredConfigConsumer.set_component(name, value, *, allow_overwrite=True)`
  and bulk `set_components(mapping, *, allow_overwrite=True)`: a supported
  post-construction path to inject or replace injected collaborator(s) — for
  collaborators that cannot exist at construction time (a circular dependency on
  the built consumer, or a lifespan-scoped resource). The value is visible via
  the read-only `components` view and included in `forwardable_components()`;
  consumers that read `components` per operation (e.g. a per-turn rebuild) pick
  it up on their next read, while consumers that consume a collaborator once at
  construction do not. `allow_overwrite=False` gives inject-only semantics (bulk
  writes are all-or-nothing on a clash — a partial write never half-wires the
  consumer).
- `StructuredConfigConsumer.EXPECTED_COMPONENTS` (`ClassVar[frozenset[str]]`):
  declare the injected collaborators a consumer requires to function — the
  read-side counterpart to `INTERNAL_COMPONENTS` (which declares what NOT to
  forward). Consumed by four new read-side helpers: `expected_components()`
  (classmethod advertise query — no instance needed, for tooling / config lint /
  a composing parent), `missing_from(available)` (classmethod pure diff — the
  pre-construction candidate check a composing parent runs against a child class
  before building it), `missing_components(available=None)` (instance pure diff
  of required-but-absent collaborators, defaulting to the consumer's own live
  components, returned not raised so the caller picks warn-vs-raise), and
  `require_components(available=None)` (raises `ConfigurationError` naming any
  missing collaborator; presence-of-key, not truthiness — a collaborator
  injected as `None` counts as satisfied). Together they let a
  consumer turn a missing or mis-wired collaborator into a clear wiring-time
  error instead of a silent no-op. Opt-in — `require_components()` is never
  auto-called at construction (so circular-dependency and post-construction
  `set_component` wiring stay valid); call it at your own wiring boundary after
  any `set_component`. Defaults to empty (zero behavior change for existing
  consumers); no MRO auto-union (a subclass extends the set explicitly).
- `RetryConfig.retry_on_exception`: a value-based exception-retry predicate —
  called with the raised exception, return `True` to retry or `False` to
  re-raise it immediately. The general form of `retry_on_exceptions` for
  retryability that depends on an error attribute (HTTP status, SQLSTATE class,
  `errno`) rather than the exception type; mutually exclusive with the type
  filter (a `ValueError` is raised if both are set). Applies to both
  `RetryExecutor.execute` and `execute_sync`.
- `RetryExecutor.execute_sync`: a synchronous entry point for the bounded-retry
  engine — the same backoff, `retry_on_exceptions`, `retry_on_result`, and
  `on_retry` / `on_failure` hook policy as `execute`, but it blocks the calling
  thread between attempts instead of awaiting, for callers with no event loop.
  Raises `TypeError` on a coroutine callable (which would create an un-awaited
  coroutine that never runs — use `execute` for those).

### Changed

- `RetryExecutor` now detects async-ness at the **result** level rather than
  only via `iscoroutinefunction` on the callable. `execute` awaits any awaitable
  result, so async callable objects (`async def __call__`) and sync callables
  returning a coroutine are handled correctly instead of being returned
  un-awaited; `execute_sync` rejects such callables with `TypeError` (closing the
  rejected coroutine so no "never awaited" warning leaks) rather than handing
  back an un-awaited coroutine.
- `RetryConfig` now validates `max_attempts` at construction, raising
  `ValueError` when it is `< 1` (including via `from_dict`). Previously a
  non-positive bound ran zero attempts and fell through to an obscure
  `RuntimeError`; it now fails loud on the misconfiguration for every consumer.

## v1.6.0 - 2026-07-15

### Added

- `sweep_stale_test_indices(host, port, *, prefixes=("test_",),
  min_age_seconds=None, now_ms=None)` in
  `dataknobs_common.testing.elasticsearch_fixtures`: an age-gated, best-effort
  reclamation of stale `test_*` Elasticsearch indices. Lists matching indices
  (a read) and deletes, by exact name, each one older than the threshold
  (default 300s, overridable via the `min_age_seconds` argument or the
  `DK_ES_TEST_INDEX_MAX_AGE_SECONDS` env var). Age-gating makes it safe under
  pytest-xdist — an in-flight index is never touched — and it never raises.
- `is_elasticsearch_available()` and the `requires_elasticsearch` pytest skip
  marker (`dataknobs_common.testing`), mirroring the existing
  `is_postgres_available` / `requires_postgres` pair, for gating
  Elasticsearch-dependent tests on a reachable cluster.
- `Capability.CONDITIONAL_WRITE` (consistency family): advertises that a
  backend enforces compare-and-set on `update`/`upsert`. A version token —
  read via `get_version` on a record store, or `get_state_version` on a
  metadata store — is passed back as `expected_version`, and a stale token
  raises `ConcurrencyError` instead of silent last-writer-wins. This is the
  single, layer-neutral identifier for the conditional-write contract, shared
  by the data-record backends and the knowledge-storage backends.

### Changed

- The shared `dataknobs_common_elasticsearch` pytest plugin now sweeps stale
  `test_*` indices once at session start (from `ensure_elasticsearch_ready`,
  after the readiness wait). Indices leaked by runs killed before fixture
  teardown no longer accumulate on the persistent dev/CI cluster volume and
  exhaust the single-node shard budget. The sweep is age-gated and best-effort,
  so it never deletes an in-flight index nor fails an otherwise-green run.
- The `is_redis_available` / `is_postgres_available` / `is_elasticsearch_available`
  service probes now resolve their host Docker-aware (arg → `$<SVC>_HOST` →
  the compose service name inside a container, else `localhost`), matching the
  paired `*_connection_params` fixtures. Previously they hard-coded
  `localhost`, so inside a container without an explicit host env the probe —
  and its `requires_*` skip marker — would report the service unavailable and
  false-skip tests that would actually run. Behavior on the host is unchanged.

### Removed

- `Capability.TRANSACTIONAL_METADATA`. The conditional-write /
  optimistic-concurrency contract it described is now advertised under the
  layer-neutral `Capability.CONDITIONAL_WRITE`; the former name read as
  metadata-document-specific and did not fit a general record store. This is
  a breaking change for any code referencing the member by name.

## v1.5.2 - 2026-07-07

### Added

- `dataknobs_common.aws`: the shared AWS session-construction layer,
  exported from the package root. `AwsSessionConfig` is the normalized,
  frozen session config (region, credentials, endpoint, retry/pool
  tuning) accepting both boto-native and dataknobs-legacy alias keys;
  `create_aioboto3_session(config, *, warm_service="s3")` builds an
  `aioboto3.Session` and warms its botocore data-file caches on a worker
  thread (via `asyncio.to_thread`) so the first client creation by any
  consumer is a cache hit rather than a blocking data-file load on the
  event loop, with a process-wide cache keyed by session kwargs **and**
  `warm_service`; `clear_aioboto3_session_cache()` resets it (test
  isolation). This is the single source of truth every AWS consumer
  routes through — `SqsEventBus` here, and the S3 data backends and
  `S3KnowledgeBackend` — with future AWS services (e.g. a
  `bedrock-runtime` LLM provider) routing through the same surface. It
  lives in `dataknobs-common` (the lowest layer) precisely so
  `SqsEventBus` can share it without an illegal upward dependency on
  `dataknobs-data`. `aioboto3` is lazy-imported inside the factory's
  worker thread, so the base install stays `dependencies = []`; the new
  `aws` optional extra (`pip install 'dataknobs-common[aws]'`) declares
  the transport.
- `AwsSessionConfig` now validates credential completeness at
  construction (fail closed): a partial explicit credential — an access
  key without its secret (or vice versa), or a session token without
  both — raises `ConfigurationError` naming the missing field, instead of
  botocore's deferred `PartialCredentialsError` at first client use (which
  for the offloaded async factory would surface from a worker thread).
  Supplying neither credential stays valid and defers to boto's default
  chain. This also closes a silent-fallback hazard in the former SQS
  session path, where a lone credential was dropped and the caller
  silently authenticated as a different ambient identity.
- `dataknobs_common.testing.is_bedrock_available()` and the
  `requires_bedrock` pytest marker. The probe is conservative and never
  makes a paid API call: it gates on the `DK_TEST_BEDROCK` opt-in env var
  (truthy) **and** resolvable AWS credentials via a lazy botocore session,
  returning `False` (skip, never fail) otherwise. Amazon Bedrock has no
  faithful local emulator, so live tests are opt-in only; the marker joins
  `requires_ollama` / `requires_localstack` for cross-package reuse.
- `AwsSessionConfig.to_session_client_kwargs(*, connect_timeout=None,
  read_timeout=None)` — the session-based counterpart to
  `to_client_kwargs()` for consumers that open `session.client(service,
  ...)`. Since credentials and region ride on the session, it returns only
  the per-client knobs: a `botocore.config.Config` carrying retry / pool
  tuning plus explicit timeouts, `endpoint_url` with the `http://` →
  `use_ssl=False` inference, and the `extra_client_kwargs` passthrough. It
  is the single builder every async consumer that opens a client from a
  session shares (`SqsEventBus`, the Bedrock LLM provider), so retry / pool
  / endpoint / SSL / timeout handling cannot drift per consumer.
  `to_boto_config_kwargs()` gained optional `connect_timeout` /
  `read_timeout` keywords (omitted when unset).

### Changed

- `SqsEventBus.connect()` now builds its session through the shared
  `create_aioboto3_session(warm_service="sqs")` factory instead of an
  inline `aioboto3.Session(...)`. This fixes a blocking-I/O-on-the-event-
  loop issue (the first `session.client("sqs")` synchronously loaded
  botocore's bundled data files on the loop) and removes the local
  session-kwarg reinvention that stood in for an illegal `dataknobs-data`
  import. Session/region/credential normalization is now shared with
  every other AWS consumer via `AwsSessionConfig`, and its per-client
  kwargs (endpoint, timeouts, retry / pool `Config`) now route through the
  shared `AwsSessionConfig.to_session_client_kwargs()` builder rather than
  a local one — adding the `http://` → `use_ssl=False` inference for
  LocalStack / MinIO endpoints.

## v1.5.1 - 2026-06-29

### Added
- `SyncLoopBridge` and the `run_coro_sync` convenience function in
  `dataknobs_common.sync_bridge` (exported from the package root). They run
  a coroutine to completion from synchronous code on a private background
  event-loop thread, returning the coroutine's value or re-raising its
  exception with the traceback preserved. Because the loop runs on a
  separate thread, both are safe to call from inside an already-running
  event loop — the `asyncio.run()` / `loop.run_until_complete()` "loop
  already running" footgun (and the `nest_asyncio` workaround the dependency
  bar rejects) is avoided by construction. Both accept an optional `timeout`
  that raises `TimeoutError` and best-effort-cancels the coroutine if it
  overruns, and concurrent `run()` calls from multiple threads are
  supported. Calling `run()` from within a coroutine already running on the
  bridge's own loop raises `RuntimeError` (symmetric with `close()`) instead
  of self-deadlocking. This is the async→sync counterpart to the existing
  sync→async `aiter_sync_in_thread`. Use a long-lived `SyncLoopBridge` for a
  synchronous wrapper that makes repeated calls; use `run_coro_sync` for
  one-off calls.

## v1.5.0 - 2026-06-22

### Added
- `TenantContext` Protocol plus `SingleTenantContext`,
  `BoundTenantContext`, `PrefixedTenantContext`, and
  `SharedCorpusTenantContext` reference implementations in
  `dataknobs_common.tenancy` (exported from the package root). A
  `TenantContext` describes the tenant scope of a backend operation;
  backends use it to compute distributed-lock keys (`lock_key(operation)`)
  and state-storage prefixes (`state_key_prefix()`) for per-tenant
  isolation, and to compare scopes (`matches(other)`). `SingleTenantContext`
  is the backwards-compatible default — its empty state prefix preserves the
  on-disk state layout of single-tenant code written before the context
  surface existed, its lock keys follow a stable canonical format, and it
  accepts `str` equality for incremental migration. Multi-tenant impls
  compose tenant + domain into lock keys and state prefixes. Build a context
  from a config mapping with
  `create_tenant_context({...})` or from `DOMAIN_ID` / `TENANT_ID`
  environment variables with `tenant_context_from_env()`.
- `Capability.STATE_BRIDGE_INBOX_ONLY` and
  `Capability.STATE_BRIDGE_BIDIRECTIONAL` members (with a `state_bridge`
  entry in `CAPABILITY_FAMILIES`). A host advertises these to declare how
  it bridges named-key state between components — consume-on-read inbox
  semantics versus symmetric read/write.
- `ScopeProjector` Protocol plus `IdentityProjector`, `ReadOnlyProjector`,
  `WhitelistProjector`, `ChainedProjector`, `CallableProjector`, and
  `CachedProjector` reference implementations in `dataknobs_common.scope`
  (exported from the package root). A `ScopeProjector` projects a runtime
  state-bearing value into a `Mapping[str, Any]` suitable for a safe-eval
  scope, a template-evaluation context, or any key-lookup-by-name surface.
  Consumers compose projectors to expose state read-only
  (`ReadOnlyProjector`), filter to a declared key set
  (`WhitelistProjector`), chain projections with later-wins merge
  (`ChainedProjector`), or memoize an expensive projection
  (`CachedProjector`). The `Capability.SCOPE_PROJECTOR_READ_ONLY` member
  lets a host advertise that its eval scope is read-only-wrapped.
- `aiter_sync_in_thread(make_iter, *, max_buffer=32)` in
  `dataknobs_common.async_iter` (exported from the package root). Drives a
  *lazy, blocking* synchronous iterator on a worker thread and pumps its
  items to an async consumer across a bounded queue, so an `async def`
  can iterate a sync generator it cannot rewrite as async — a streaming
  file/format parser, a sync DB cursor, a paginated SDK iterator —
  without stalling the event loop. Unlike `asyncio.to_thread(list, it)`
  it does not buffer the whole iterator: the producer blocks once
  `max_buffer` items are unconsumed (backpressure), so streaming is
  preserved. Abandoned iteration (`break` / exception / cancellation)
  signals the producer to stop, `close()`s the source iterator (releasing
  its file handle / cursor), and joins the worker thread — no leaked
  thread, no dangling handle; the worker is a daemon so it can never
  block process exit. Exceptions from the factory or during iteration
  propagate to the consumer. The waiting consumer parks on an
  `asyncio.Event` (no executor polling), so many concurrent streams do
  not consume the default thread-pool, and the teardown thread-join is
  cancellation-shielded. `max_buffer` must be `>= 1` (a `0`/unbounded
  queue would defeat backpressure) and defaults to `32`.
- `assert_no_blocking()` context manager and the `no_blocking` pytest
  fixture in `dataknobs_common.testing` (auto-discovered via the
  `dataknobs_common_blocking` pytest11 plugin). A runtime detector that
  fails a test if a blocking syscall (`time.sleep`, `open`, blocking
  socket/os reads and writes, the sync `sqlite3` driver, …) runs on the
  event loop inside the block — turning an otherwise-invisible
  loop-blocking defect into a deterministic, reproduce-first test
  failure. Wrap the awaited operation under test: the block fails against
  a backend that blocks the loop and passes once it uses an async
  transport or offloads via `asyncio.to_thread`. Backed by the
  `blockbuster` dev/test-only dependency (never imported by runtime
  code); `is_blockbuster_available()` and `blocking_error_type()` gate
  and assert against it, and the ready-made `requires_blockbuster`
  skip marker decorates such tests so they skip cleanly when the
  dependency is absent (preferred over a hand-rolled `skipif`).
  Consumers guarding their own async backends add `blockbuster` to
  their dev dependencies and get the construct for free.
- `close_if_owned(resource, owns, *, on_error=None)` and its synchronous
  counterpart `close_if_owned_sync(...)` in `dataknobs_common.lifecycle`
  (also re-exported from the top-level namespace). The canonical
  owned-vs-injected teardown guard: a collaborator is closed only when
  the holder owns it (`owns` is True), it is not None, and it exposes a
  `close()` method — an injected collaborator is left open for its owner.
  Pass `on_error` to error-isolate the close (catch the exception and
  hand it to a callback, e.g. a logger) so one failing subsystem in a
  teardown cascade does not abort the rest; `asyncio.CancelledError`
  always propagates. Used across the data, bots, llm, and fsm packages
  to keep the ownership-gated close idiom consistent.
- Three `Capability` identifiers in the observability family:
  `INGEST_EVENT_PUBLICATION`, `BACKEND_STATE_OBSERVABILITY`, and
  `EXECUTION_TRACKING`. Knowledge-ingestion, backend-state, and
  tool-execution surfaces advertise these so consumers can query
  support before composing observability callbacks.
- `CallbackRegistry[CallbackT]` and the `CallbackOrdering` Protocol in
  `dataknobs_common.callbacks` (also re-exported from the top-level
  namespace). In-process named-callback dispatch with sync and async
  fire, pluggable ordering, and per-registry error policy. Built-in
  orderings: `FIFOOrdering` (default; insertion order),
  `PriorityOrdering` (numeric priority, lower fires first, FIFO
  tiebreaker), `StageOrdering` (named stages; unknown stages sort to
  the end), and `CompositeOrdering` (first non-zero compare wins).
  Error policies: `ErrorPolicy.RAISE` (re-raise the first failure,
  abort the rest), `ErrorPolicy.LOG_AND_CONTINUE` (default — log and
  continue), `ErrorPolicy.LOG_AND_RAISE_AT_END` (run every callback
  then raise `BatchedCallbackError` carrying every failure). Testing
  constructs `CapturingCallbackRegistry` (real dispatch plus
  per-fire `(topic, payload)` capture) and `RecordingCallbackRegistry`
  (records without dispatching to registered callbacks) ship in the
  same module so consumer test suites import them like `EchoProvider`.
  Calling `clear()` drains entries in place — the registry instance,
  its ordering, and its error policy survive across clears so external
  references stay valid.
- Compose a `CallbackRegistry` with any
  `dataknobs_common.events.EventBus` via
  `registry.also_publish_to(bus, topic_prefix="…")`: every fired
  payload is additionally published to the bus under
  `topic_prefix + topic`, wrapped in an `Event` carrying
  `EventType.CUSTOM`. Local callbacks still run; the bus is the
  cross-replica observability substrate. Multiple fan-out targets
  compose by calling `also_publish_to` once per target.
  Fan-out is non-load-bearing observability: by default a failed bus
  `publish` is logged and swallowed so it can neither abort nor mask
  the operation being observed. A consumer needing publish failures to
  be fatal opts out per-target with
  `also_publish_to(bus, isolate_errors=False)`;
  `asyncio.CancelledError` always propagates regardless.
  `registry.supports_event_bus_emission()` exposes whether at least
  one fan-out target is configured without reaching into private
  state. Calling `fire()` (sync) with fan-out configured from inside
  a running event loop raises `TypeError`; consumers must use
  `fire_async` to guarantee the bus publish completes before dispatch
  returns and to surface any publish failure. The no-running-loop
  branch of `fire()` drives fan-out to completion via `asyncio.run`
  before returning. `RecordingCallbackRegistry` (testing double)
  implements the full duck-typed surface — `register` / `unregister`
  / `clear` / `set_ordering` / `callback_count` / `fire` /
  `fire_async` — so injecting it where a real `CallbackRegistry` is
  expected does not raise `AttributeError`.
- `BackendRegistry[T_co]` runtime_checkable Protocol in
  `dataknobs_common.registry` (also re-exported from
  `dataknobs_common`). Stable `isinstance` target for "is this thing a
  registry-like object?" across both the item-shape `Registry` and the
  factory-shape `PluginRegistry`. Deliberately minimal — only `name`
  (property), `has(key)`, `list_keys()`, and `unregister(key)` —
  covering the four methods every registry-like adopter must offer.
  Both `Registry` and `PluginRegistry` structurally conform without
  any inheritance refactor. Joins `ResourceResolver`, `Discriminator`,
  and `CapabilityContract` as the cross-cutting Protocols re-exported
  from the top-level namespace. Consumers needing
  registry-kind-specific methods (`create` / `create_async` /
  `get_factory` for `PluginRegistry`; `get_metrics` / `list_items` /
  `items` / `count` / `clear` for `Registry`) should `isinstance`
  against the concrete class.
- `PluginRegistry.create()` and `PluginRegistry.create_async()` shape
  their not-found error via two opt-in constructor kwargs:
  `not_found_kind: str | None = None` and
  `not_found_exception: type[Exception] = NotFoundError`. The default
  shape is unchanged (`NotFoundError("Plugin '<key>' not registered",
  context={...})` — the principled `DataknobsError`-rooted form
  consumers catch programmatically). Setting
  `not_found_kind="event bus backend"` plus
  `not_found_exception=ValueError` produces
  `ValueError("Unknown event bus backend: <key>. Available backends:
  <sorted-keys>")` for domain shims preserving a historical
  `ValueError` contract. Non-`DataknobsError` exception classes
  receive the message only (no `context=` kwarg, which would crash
  stdlib exceptions).
- `PluginRegistry.register()` accepts `allow_overwrite=` as a
  keyword-only alias for `override=`, matching the
  `Registry.register()` spelling. When explicitly `True` or `False`,
  `allow_overwrite` wins; `None` (the default) leaves `override`
  unmodified. Positional registrations and `override=`-keyword
  registrations behave identically to before this alias was added.
- `PluginRegistry.has(key)` delegates to `is_registered(key)`. Added so
  `PluginRegistry` structurally conforms to the new `BackendRegistry`
  Protocol.
- `PluginRegistry` documents the per-input-shape registry split
  convention in its class docstring (with a worked example): when
  adopting `PluginRegistry` for a Protocol parameterized by input
  shape (`ResourceResolver[KeyT, ValueT]`, `Discriminator[InputT,
  KindT]`), prefer N typed registries — one per concrete input shape —
  over one flat registry with `validate_type=Any`. The typed
  `validate_type=` is load-bearing under consumer-extensibility: an
  out-of-tree backend conforming to the wrong Protocol shape would
  silently register and only fail at use-time without the constraint.
- Declarative capability advertisement in `dataknobs_common.capabilities`
  (also re-exported from `dataknobs_common`). The `Capability` enum
  declares stable identifiers for cross-cutting optional features
  organized into families: tenancy (`TENANT_SCOPED_CHUNKS`,
  `TENANT_SCOPED_LOCKS`, `TENANT_SCOPED_STATE`,
  `PER_TENANT_RATE_LIMITS`), observability
  (`EVENT_BUS_EMISSION`, `CALLBACK_REGISTRY`, `METRICS_EMISSION`),
  consistency (`SNAPSHOT_ISOLATION`, `TRANSACTIONAL_METADATA`,
  `STREAMING_READS`, `STREAMING_WRITES`), and composition
  (`KEY_PATTERN_FILTERING`, `CHANGE_SUBSCRIPTION`). Members are
  `str`-typed for stable serialization and JSON-friendly logging. The
  `CAPABILITY_FAMILIES` mapping (also re-exported) gives consumers a
  precomputed `family → frozenset[Capability]` lookup so "all tenancy
  capabilities" is a one-liner rather than a hand-rolled set. Classes
  advertise via the `CapabilityContract` protocol — `CapabilityMixin`
  reads from a
  `SUPPORTED_CAPABILITIES: ClassVar[frozenset[CapabilityLike]]`
  declaration (the `CapabilityLike = Capability | str` alias is also
  re-exported, so consumer-defined raw-string capabilities require no
  `# type: ignore`); `DynamicCapabilityMixin` computes the capability
  set from `__init__` state via the `_compute_instance_capabilities()`
  override hook with a cache invalidated through
  `_invalidate_capability_cache()`. Subclasses of
  `DynamicCapabilityMixin` are responsible for their own
  `super().__init__(...)` chain and MUST call
  `_init_capability_cache()` from their `__init__` — the mixin does
  not forward `__init__` args through cooperative multiple inheritance,
  avoiding the `*args, **kwargs` → `object.__init__` collision when an
  adopter pairs the mixin with another base class. List the mixin
  FIRST among bases. `require_capability(host, capability)` is a
  pre-call guard raising `CapabilityNotSupportedError`;
  `CapabilityNotSupportedError` extends `OperationError` (and thereby
  `DataknobsError`), records the offending capability identifier and
  host class name on `context` for structured logging, and exposes the
  same data via the `.capability` / `.host` attribute pair.
  Consumer-defined capabilities are supported via raw strings —
  `supports()` and `require_capability()` accept either `Capability`
  enum members or arbitrary strings.
- Composing reference implementations in `dataknobs_common.discriminator`
  (also re-exported from `dataknobs_common`): `CallableDiscriminator`
  (wraps a `Callable[[InputT], KindT]` for ad-hoc classifier construction),
  `MappingDiscriminator` (fast lookup against a static `Mapping` with a
  `default` fallback; `frozen=True, eq=False` so identity hashing
  applies — auto-generated value equality would make instances
  unhashable because the typical `mapping` argument is a `dict`),
  `MultiFieldDiscriminator` (classifies multiple fields of a
  mapping-shaped payload via per-field discriminators — missing fields
  surface as `None` in the result dict so consumers can distinguish
  "absent" from "classified as None"; result key order matches
  `field_discriminators` iteration order, which is insertion-ordered
  when a `dict` literal is passed and unspecified for hand-rolled
  `Mapping` impls without an ordered iteration contract), and
  `ChainedDiscriminator` (tries each inner discriminator in order; the
  first result that differs from `default` wins). Async siblings
  `AsyncCallableDiscriminator` and `AsyncChainedDiscriminator` round
  out the surface; the latter mixes sync and async inner
  discriminators in a single chain. Useful for event-routing pipelines
  that classify multiple aspects of a payload through one composable
  Protocol surface, and for layered classification (cheap rule →
  expensive fallback).
- Generic resource-lookup-by-key Protocols
  (`ResourceResolver[KeyT, ValueT]` and
  `AsyncResourceResolver[KeyT, ValueT]`) in `dataknobs_common.resolver`,
  also re-exported from `dataknobs_common`. Single `resolve(key)` method
  returning the value or `None`; idempotent at the protocol level and
  non-mutating on the input key. Reference implementations include
  `MappingResolver` (wraps a `Mapping`), `CallableResolver`,
  `DefaultingResolver` (substitutes a default for `None`; the
  `resolve()` return type is tightened to `_ValueT` rather than the
  Protocol's `_ValueT | None` since this wrapper's whole purpose is to
  eliminate the `None` case for consumers),
  `CachedResolver` (LRU; `None` returns are NOT cached so transient
  misses don't persist), `CompositeResolver` (first non-`None` wins),
  `NullResolver` (always returns `None`), and async siblings
  `AsyncCallableResolver` and `AsyncCachedResolver` (asyncio-Lock-guarded
  insertion). Five vector-store partition resolvers
  (`NullPartitionResolver`, `MetadataKeyPartitionResolver`,
  `TemporalPartitionResolver`, `CallablePartitionResolver`,
  `JoiningPartitionResolver`) cover the common partition shapes:
  per-tenant, per-content-type, temporal bucketing
  (`year`/`quarter`/`month` — bucket validated at construction),
  arbitrary callable, and composite combinations joined by a separator.
  `JoiningPartitionResolver` is distinct from `CompositeResolver`:
  it CONCATENATES every inner resolver's output, while
  `CompositeResolver` ALTERNATES (first-non-`None` wins).
  `MetadataKeyPartitionResolver` rejects non-scalar metadata values
  (list, dict, set, custom objects) by returning `default` rather than
  silently `str()`-coercing them into garbage partition names.
- `Discriminator[InputT, KindT]` and `AsyncDiscriminator[InputT, KindT]`
  Protocols (`@runtime_checkable`, in `dataknobs_common.discriminator`,
  also re-exported from `dataknobs_common`). One generic shape for
  value-to-kind classification across the codebase — backend-key
  classifiers, ML-backed label classifiers, and payload-field
  discriminators can all satisfy a single Protocol shape rather than
  N specific interfaces. `InputT` is contravariant and `KindT` is
  covariant, matching the substitution rules a consumer would expect
  when composing classification pipelines. Implementations MUST be
  deterministic (same input → same kind within a process) and MUST NOT
  mutate the input value.
- `dataknobs_common.expressions.SAFE_BUILTINS` gains
  `frozenset`, `sum`, `any`, `all`, and `reversed`. These extend the
  safe-builtin allowlist used by `safe_eval` / `safe_eval_value`
  and shared across every config-authored expression context
  (wizard transition conditions, field derivation expressions, and
  any other consumer that builds on the helper). Rationale:
  `any` / `all` unlock the idiomatic predicate shape used by the
  wizard `intent_confirm:` primitive's synthesized `on_no_match`
  condition (`not any(data.get(k) for k in [...])`); `sum` covers
  the common `sum(1 for x in items if cond)` counting / aggregation
  pattern in derivation expressions; `reversed` and `frozenset`
  round out the symmetry with the existing `sorted` and the
  existing `str`/`int`/`list`/`dict`/`tuple`/`set` type-constructor
  group. The allowlist still excludes `getattr`, `setattr`,
  `delattr`, `globals`, `locals`, `compile`, `eval`, `exec`,
  `__import__`, `open`, and `breakpoint`.
- `StructuredConfigConsumer.forwardable_components()` and the
  `INTERNAL_COMPONENTS: ClassVar[frozenset[str]]` ClassVar — the
  documented mixin contract for composing classes that build child
  consumers from a registry. A subclass declares the names of
  collaborators it consumes itself (default: empty); the helper returns
  a fresh dict of `self.components` minus those names, ready to spread
  into a child's construction call. Strictly additive — the empty
  default makes it a no-op for the 30+ existing adopters that don't
  compose children. First in-tree adopter is `WizardReasoning` (see the
  `dataknobs-bots` CHANGELOG); the pattern is the documented extension
  contract for consumer-authored composing strategies (see the
  `dataknobs-bots` USER_GUIDE "Building your own composing strategy"
  subsection).
- `dataknobs_common.testing.assert_dataclass_config_matches_ctor` and
  `assert_factory_kwargs_match_ctor` now default-ignore the
  `_forwarded_components` ctor parameter (alongside the existing `self`,
  `config`, and `_components`). Mixin adopters with a back-compat
  positional ctor shape (the `WizardReasoning` / `ResourcePool` pattern)
  can use the documented `_forwarded_components` plumbing keyword to
  capture `from_config`'s `**kwargs` and route them into the mixin's
  `_components` channel without polluting the parity test with a
  per-class allowlist entry.
- `dataknobs_common.events.create_event_bus_async(config)` — async
  counterpart to `create_event_bus`. Dispatches through
  `event_bus_backends.create_async(config=config)` so out-of-tree
  backends exposing `from_config_async` are detected and awaited. Today
  every built-in backend constructs synchronously, so the async shim
  returns the same instance type as the sync shim; the surface is
  shipped for API symmetry and consumer-extensibility.
- `dataknobs_common.locks.create_lock_async(config)` — async
  counterpart to `create_lock`. Dispatches through
  `lock_backends.create_async(config=config)` so out-of-tree backends
  exposing `from_config_async` are detected and awaited. Today every
  built-in backend constructs synchronously, so the async shim returns
  the same instance type as the sync shim; the surface is shipped for
  API symmetry and consumer-extensibility.
- `dataknobs_common.ratelimit.rate_limiter_backends` —
  `PluginRegistry[RateLimiter]` exposing the consumer-extensibility
  surface that previously did not exist for rate limiters. Previously,
  the only way to add a backend was to fork
  `dataknobs_common.ratelimit.limiter` and edit its `if/elif` chain.
  Register a custom backend with
  `rate_limiter_backends.register("name", factory)` and select it via
  `create_rate_limiter({"backend": "name", ...})`. Factory signature is
  `(config: dict, *, parsed: RateLimiterConfig) -> RateLimiter` — the
  parsed `RateLimiterConfig` is forwarded from the shim so backends
  don't re-parse the rate / category config. Conforms to
  `BackendRegistry`. Also re-exported from the top-level
  `dataknobs_common` namespace.
- `dataknobs_common.ratelimit.create_rate_limiter_async(config)` —
  async counterpart to `create_rate_limiter`. Performs the same
  top-level rate / category normalization as the sync shim ahead of the
  registry dispatch, then dispatches through
  `rate_limiter_backends.create_async(config=config, parsed=parsed)` so
  out-of-tree backends exposing `from_config_async` are detected and
  awaited. Today every built-in backend constructs synchronously, so
  the async shim returns the same instance type as the sync shim; the
  surface is shipped for API symmetry and consumer-extensibility. Also
  re-exported from the top-level `dataknobs_common` namespace.
- `dataknobs_common.resolver.resolver_backends` —
  `PluginRegistry[ResourceResolver[Any, Any]]` exposing a
  consumer-extensibility surface for generic key→value resolvers.
  Built-in factories: `"mapping"`, `"callable"`, `"composite"`,
  `"defaulting"`, `"cached"`, `"null"` (one per in-tree reference
  implementation). Factory signature is
  `(config: dict[str, Any]) -> ResourceResolver[Any, Any]`. Register a
  custom backend with `resolver_backends.register("name", factory)` and
  select it via `resolver_backends.create({"backend": "name", ...})` —
  or, when the discriminator field is unset, the default `"mapping"`
  factory is selected (the `config_key_default` semantic), letting a
  `{"mapping": {...}}` config skip the discriminator entirely.
  `validate_type=ResourceResolver` pins the registered backends to the
  `ResourceResolver` Protocol so a structurally non-conforming factory
  return fails fast at `create()`-time rather than at use-time.
  Conforms to `BackendRegistry`. Also re-exported from the top-level
  `dataknobs_common` namespace.
- `dataknobs_common.resolver.partition_resolver_backends` —
  `PluginRegistry[Any]` exposing a consumer-extensibility surface for
  vector-store partition resolvers (record→partition-name lookups).
  Built-in factories: `"null"` (default), `"metadata_key"`,
  `"temporal"`, `"callable"`, `"joining"`. Distinct namespace from
  `resolver_backends` per the per-input-shape split convention
  documented on `PluginRegistry` — partition resolvers key on a record
  rather than a `KeyT`, and no declared partition Protocol exists, so
  `validate_type=` is intentionally unset (a flat registry with
  `validate_type=ResourceResolver` would silently accept either input
  shape and only fail at use-time). Register a custom backend with
  `partition_resolver_backends.register("name", factory)` and select it
  via `partition_resolver_backends.create({"backend": "name", ...})`.
  Conforms to `BackendRegistry`. Also re-exported from the top-level
  `dataknobs_common` namespace. Neither resolver registry ships a
  standalone `create_resolver()` / `create_partition_resolver()`
  convenience shim (asymmetric with the `create_event_bus()` /
  `create_lock()` / `create_rate_limiter()` shape from earlier in the
  series) — the registries are surfaced directly. There is no top-level
  rate / category parsing step to perform ahead of dispatch (which is
  what justified the shim in the rate-limiter case), and a
  `{"mapping": {...}}` config can already skip the discriminator via
  `config_key_default="mapping"`, so a shim would add no value over
  `resolver_backends.create({...})`.

### Changed
- ruff's `ASYNC` lint family (`flake8-async`) is now enforced for this
  package, so blocking I/O on the event loop inside `async def` code is
  caught at lint time; the `assert_no_blocking()` construct proves the
  runtime behavior. See the `async-transport` authoring rule.
- **Breaking:** Backend-factory construction errors raised by
  `create_event_bus()` / `create_event_bus_async()` are now wrapped in
  `OperationError` (with the original exception preserved via
  `__cause__`) — previously they propagated unwrapped as the originating
  type. Each built-in backend raises its own exception type from its
  construction path: `SqsEventBus` with a missing `queue_url` raises
  `ValueError` from `SqsEventBusConfig.__post_init__`; `PostgresEventBus`
  raises `ConfigurationError` from `normalize_postgres_connection_config`
  when no connection config is resolvable, or `ValueError` from
  `PostgresEventBusConfig.__post_init__` for an empty-after-sanitization
  `channel_prefix`; `InMemoryEventBus` and `RedisEventBus` have no
  construction-time validation today (defaulted fields, no
  `__post_init__`), so they don't surface this change in practice — but
  if a future validation is added or an out-of-tree backend's factory
  raises during construction, the same wrapping applies. The
  unknown-backend path is NOT affected — it still raises `ValueError`
  with the same `"Unknown event bus backend: <key>. Available backends:
  …"` message text, and it is raised *before* the `OperationError`
  wrapper engages, so it can never surface as `OperationError`.
  Consumers catching the originating type around `create_event_bus()`
  to catch *construction* failures should switch to catching the
  common base `DataknobsError` (which covers `OperationError` and
  `ConfigurationError`) — the unknown-backend `ValueError` propagates
  separately and needs no special-casing to distinguish. Tests
  asserting on specific exception types around invalid construction
  config need the same update.
- `dataknobs_common.events.event_bus_backends` is now a
  `PluginRegistry[EventBus]` (was `Registry[EventBusFactory]`). The
  registration surface (`event_bus_backends.register("name", factory)`),
  the `create_event_bus({"backend": "name", ...})` resolution shape,
  the unknown-backend error message text, and the `ValueError`
  exception class (for the unknown-backend path) are unchanged. The
  `EventBusFactory` typealias is preserved. Consumers checking "is
  this a registry-like thing?" via
  `isinstance(event_bus_backends, Registry)` should switch to
  `isinstance(event_bus_backends, BackendRegistry)` — the shared
  runtime_checkable Protocol both `Registry` and `PluginRegistry`
  structurally conform to. The `event_bus_backends.unregister(name)`
  return value is now `None` (was the previously-registered factory);
  existing in-tree usages discard the return value.
- `create_event_bus_async` is now re-exported from the top-level
  `dataknobs_common` namespace (was only reachable via
  `dataknobs_common.events`) for symmetry with the existing top-level
  `create_event_bus` re-export.
- **Breaking:** Backend-factory construction errors raised by
  `create_lock()` / `create_lock_async()` are now wrapped in
  `OperationError` (with the original exception preserved via
  `__cause__`) — previously they propagated unwrapped as the
  originating type. Each built-in backend raises its own exception
  type from its construction path: `PostgresAdvisoryLock` raises
  `ConfigurationError` from `normalize_postgres_connection_config`
  when no connection config is resolvable, or `ValueError` from
  `_validate_url_component` (via the normalizer) when `host` or
  `database` contain shell-unsafe characters; `InProcessLock` has no
  construction-time validation today (defaulted fields, no
  `__post_init__`), so it doesn't surface this change in practice —
  but if a future validation is added or an out-of-tree backend's
  factory raises during construction, the same wrapping applies. The
  unknown-backend path is NOT affected — it still raises `ValueError`
  with the same `"Unknown lock backend: <key>. Available backends:
  …"` message text, and it is raised *before* the `OperationError`
  wrapper engages, so it can never surface as `OperationError`.
  Consumers catching the originating type around `create_lock()` to
  catch *construction* failures should switch to catching the common
  base `DataknobsError` (which covers `OperationError` and
  `ConfigurationError`) — the unknown-backend `ValueError` propagates
  separately and needs no special-casing to distinguish. Tests
  asserting on specific exception types around invalid construction
  config need the same update.
- `dataknobs_common.locks.lock_backends` is now a
  `PluginRegistry[DistributedLock]` (was `Registry[LockFactory]`). The
  registration surface (`lock_backends.register("name", factory)`),
  the `create_lock({"backend": "name", ...})` resolution shape, the
  unknown-backend error message text, and the `ValueError` exception
  class (for the unknown-backend path) are unchanged. The
  `LockFactory` typealias is preserved. Consumers checking "is this a
  registry-like thing?" via `isinstance(lock_backends, Registry)`
  should switch to `isinstance(lock_backends, BackendRegistry)` — the
  shared runtime_checkable Protocol both `Registry` and
  `PluginRegistry` structurally conform to. The
  `lock_backends.unregister(name)` return value is now `None` (was
  the previously-registered factory); existing in-tree usages discard
  the return value.
- `create_lock_async` is re-exported from the top-level
  `dataknobs_common` namespace alongside the existing
  `create_lock` re-export, matching the events-side symmetry.
- **Breaking:** Backend-factory construction errors raised by
  `create_rate_limiter()` / `create_rate_limiter_async()` are now
  wrapped in `OperationError` (with the original exception preserved
  via `__cause__`) — previously they propagated unwrapped as the
  originating type. Each built-in backend raises its own exception type
  from its construction path: `PyrateRateLimiter` raises `ImportError`
  when `pyrate-limiter` is not installed, or `ValueError` from its
  bucket-config validation. `InMemoryRateLimiter` has no
  construction-time validation today (no `__post_init__`), so it
  doesn't surface this change in practice — but if a future validation
  is added or an out-of-tree backend's factory raises during
  construction, the same wrapping applies. The top-level
  rate / category normalization (`_parse_config`) runs *before* the
  registry dispatch, so missing-`rates` and malformed-rate-dict errors
  still propagate as `ValueError` unwrapped (they're caught before any
  backend factory engages). The unknown-backend path is similarly NOT
  affected — it still raises `ValueError` with the same `"Unknown rate
  limiter backend: <key>. Available backends: …"` message text, and is
  raised by the registry *before* the `OperationError` wrapper engages.
  Consumers catching the originating type around `create_rate_limiter()`
  to catch *construction* failures (e.g. missing optional pyrate
  dependency) should switch to catching the common base `DataknobsError`
  (which covers `OperationError`) — the normalization `ValueError` and
  the unknown-backend `ValueError` continue to propagate separately and
  need no special-casing to distinguish.
- `dataknobs_common.ratelimit.create_rate_limiter` now dispatches the
  `backend` key through the new `rate_limiter_backends` registry
  instead of an inline `if/elif` chain. The shim continues to run the
  top-level rate / category normalization (`_parse_config`) ahead of
  the registry dispatch, so backend factories receive both the raw
  `config` dict and the parsed `RateLimiterConfig` via the keyword
  `parsed=`. The default backend (`"memory"`) and the public function
  signature are unchanged. The unknown-backend error message text
  (`"Unknown rate limiter backend: <key>. Available backends: …"`) and
  the `ValueError` exception class are unchanged.

### Fixed
- `PyrateRateLimiter.try_acquire` (and therefore `acquire`, which polls
  it) now performs its bucket I/O without blocking the event loop when
  configured with a blocking bucket backend (`sqlite` / `redis` /
  `postgres`). Those backends drive a synchronous bucket transport
  (disk / socket) — both the per-acquire bucket operation and the lazy
  first-call bucket construction previously ran on the loop, stalling it.
  The synchronous call is now offloaded onto a worker thread via
  `asyncio.to_thread`. The offload is gated on the bucket backend, decided
  once at construction: the default `memory` bucket is pure in-memory and
  stays on the loop, so the common hot path keeps its zero-thread-dispatch
  behaviour. Limit enforcement, ordering, and the async-bucket contract are
  unchanged; no public signature changed and no new runtime dependency was
  added.
- `PyrateRateLimiter.close()` and `reset()` now release the bucket transport
  they own instead of only dropping the in-memory bucket registry. For the
  `sqlite` backend the connection this limiter opened is closed (previously
  it leaked until garbage collection); for `redis` the client this limiter
  built is closed. A caller-supplied `postgres` pool is deliberately left
  open (the caller owns it). The release runs off the event loop via
  `asyncio.to_thread` for blocking backends, matching `try_acquire`.
- `PyrateRateLimiter.acquire()` now backs off its poll interval
  exponentially (capped at 1s) instead of polling every 50ms. For blocking
  bucket backends each poll dispatches a worker thread, so a long wait under
  many concurrent waiters no longer risks saturating the shared default
  executor; short waits stay responsive (the first poll is still 50ms) and
  the timeout deadline is still honoured promptly.
- `dataknobs_common.expressions._validate_ast` now blocks
  `.format()` and `.format_map()` calls on any attribute. The
  format-spec mini-language performs runtime attribute access via
  `{N.attr}` syntax that bypasses the existing AST-level dunder
  check — `'{0.__class__}'.format(())` would have reached the tuple
  class, and the same chain extends to the classic
  `__bases__[0].__subclasses__()` sandbox-escape vector. f-strings
  are unaffected: their substitutions go through normal AST
  validation, so `f'{x.__class__}'` is still blocked by the dunder
  check and the legitimate `f'value is {x}'` shape still works.
  The blocked-call error message recommends f-strings as the
  replacement.

## v1.4.0 - 2026-05-26

### Added
- `dataknobs_common.structured_config` module — typed configuration
  meta-abstraction. `StructuredConfig` is a frozen-dataclass base with
  auto-derived `from_dict()` / `to_dict()` via `dataclasses.fields()`
  introspection; override `_normalize_dict(cls, raw)` for pre-projection
  dict-shape normalization (e.g., `normalize_postgres_connection_config`
  routing). Per-class invariants live in `__post_init__`; per-class
  normalization in `_normalize_dict` — never override `from_dict`
  directly. `from_dict` recurses into fields whose declared type is (or
  contains) a `StructuredConfig` subclass — `SubCfg`, `SubCfg | None`,
  `list[SubCfg]`, `tuple[SubCfg, ...]`, `set[SubCfg]`,
  `frozenset[SubCfg]`, `dict[K, SubCfg]`, and `dict[K, list[SubCfg]]` are
  all rebuilt from their raw dict shape (recursion is bounded by the
  static field-type graph; values already typed pass through;
  polymorphic selection — a discriminator key, or a union of several
  concrete sub-configs — stays in the subsystem registry / object-graph
  layer and passes through uncoerced). `from_dict` likewise rebuilds
  `Enum`-typed fields from a raw member value (`{"mode": "fast"}` →
  `Mode.FAST`) through the same container / `| None` shapes, so configs
  load cleanly from YAML/JSON where enums arrive as strings; an
  unrecognised value passes through for the constructor to reject.
  `to_dict()` is the in-process form (enum members verbatim, callables by
  identity), and the companion `to_json_dict()` renders enum members as
  their `.value` at every depth so
  `from_dict(json.loads(json.dumps(cfg.to_json_dict())))` round-trips for
  configs whose other fields are JSON-native.
  `StructuredConfigConsumer[ConfigT]` is the generic
  mixin for classes constructed from a `StructuredConfig` subclass: it
  provides `__init__(config: ConfigT | Mapping | None, **kwargs)`
  typed/dict/loose dispatch (mixing typed `config=` with loose kwargs
  raises `TypeError`), a typed `self.config` property, a
  `cls.from_config(config)` one-liner, a `cls.from_config_async(config)`
  async entry point (sync assemble + `await _ainit()`), and `_setup()`
  (sync) / `_ainit()` (async) subclass hooks. `from_config_async` is the
  canonical async-construction entry — the only path that runs `_ainit`;
  the base `from_config` is synchronous and never runs it. An object
  whose canonical construction is async but that must keep a public
  `await X.from_config(...)` API may override `from_config` with a
  one-line async delegator (`return await cls.from_config_async(config,
  **components)`) — the blessed counterpart to the back-compat `__init__`
  shortcut, routing through `_coerce_config` / `_setup` / `_ainit` so the
  override is lifecycle-faithful rather than returning a half-built
  instance. `__init__` calls
  `super().__init__()` so the mixin composes into a cooperative
  multiple-inheritance hierarchy — list it first among the bases so its
  `__init__` is the construction entry point. The four event-bus
  backends are the first adopters; downstream packages (data, vector
  stores, bots) follow over subsequent releases.
- `dataknobs_common.serialization.jsonify(value)` — public recursive
  utility that replaces every `Enum` member with its `.value`, descending
  through `dict` / `list` / `tuple` containers and into each member's
  `.value` (so an enum-of-enum normalises fully), and passing all other
  values (callables, `type` objects, `set`s) through untouched. Lossless
  and narrow — the counterpart to the lossy, dropping `sanitize_for_json`.
  It is the engine behind `StructuredConfig.to_json_dict()` and is
  re-exported at the top level as `dataknobs_common.jsonify`.
- `StructuredConfig` automatically redacts credential fields from
  `repr`. A subclass declares its credential field names in a
  `_SENSITIVE_FIELDS: ClassVar[frozenset[str]]` and the base masks each
  non-empty value as `'***'` in `repr(config)` — no per-subclass
  `__repr__` needed. The redacting repr is installed by
  `__init_subclass__` (before the subclass's `@dataclass` decorator
  runs, so a dataclass-generated plaintext repr is never produced and an
  intermediate base's generated repr cannot shadow it), making the
  redaction inheritance-safe at every level of the config hierarchy.
  `None` and `""` render verbatim (an unset credential is not a secret);
  `to_dict()` is never redacted, so round-trip is preserved. This keeps
  secrets out of logs that interpolate `repr(config)`, tracebacks, and
  pytest failure output. In `dataknobs-common`, `RedisEventBusConfig`
  (`password`), `PostgresEventBusConfig` (`connection_string`),
  `SqsEventBusConfig` (`aws_access_key_id` / `aws_secret_access_key`,
  migrated off the prior `repr=False` field flag), and `PostgresLockConfig`
  (`connection_string`) adopt it. Redaction also descends into raw
  `Mapping`/`list` field values, masking any interior key in a module
  default set (`api_key`, `password`, `connection_string`, the compound
  `*_secret*` / `*_token` credential names, and the AWS keys) unioned with
  the class's `_SENSITIVE_FIELDS`. This closes the gap where a credential
  nested inside an intentionally-untyped polymorphic section (a
  `vector_store` / `embedding` / `llm` dict held raw because its schema is
  owned by another package and dispatched by a discriminator key) printed in
  cleartext. The default set holds only unambiguous credential names — the
  bare generics `token` and `secret` are excluded, since a false positive
  there would mask a benign key inside a third-party opaque section the
  consumer can neither rename nor remove. Interior matching is exact and
  case-insensitive (a benign `access_token_expiry` is untouched), truthy-only,
  and depth-bounded — and likewise display-only, so `to_dict()` and
  round-trip are unchanged. `register_sensitive_interior_key(*names)` extends
  the interior set process-globally (add-only — redaction is fail-closed, so
  configuration can never switch masking off) for consumers whose custom
  opaque sections use a non-default credential key. The interior-descent depth
  bound defaults to 6 (ample for the ~2-3-level real shapes); a subclass with
  an unusually deep raw section may raise it via the `_MAX_REDACT_DEPTH`
  ClassVar but never lower it below the floor — a below-floor or non-int value
  raises `ValueError` at class definition (lowering would shrink the masked
  region).
- `dataknobs_common.testing.assert_structured_config_consumer(cls)` —
  unified parity guard combining structural checks: `CONFIG_CLS`
  declared, is a `StructuredConfig` subclass, dataclass field set
  matches the consumer ctor surface, the mixin precedes other bases in
  the MRO (so its `__init__` is the entry point), entry-point symmetry
  (an overridden `from_config_async` routes through `_coerce_config`; an
  overridden `from_config` routes through `_coerce_config` when sync, or
  delegates to `from_config_async` when async — pinning the blessed
  async-canonical delegator), and (optional)
  the registry factory delegates to `from_config`. Bundles the
  `assert_dataclass_config_matches_ctor` /
  `assert_factory_kwargs_match_ctor` checks for adopters of the
  structured-config primitives.
- `dataknobs_common.testing.assert_config_attribute_access_matches_dataclass(consumer_cls, config_cls)`
  — AST drift guard for the *body-access* direction: asserts every
  `self.config.<attr>` a consumer reads (walked across its full MRO, so
  inherited base-class reads are covered) is a field or attribute of its
  typed config dataclass. Complements
  `assert_dataclass_config_matches_ctor` (which guards the ctor-surface
  direction). Config *methods* (`clone`, `generation_params`) are valid
  reads; the walk is scoped to `self.<config_attr>.<attr>` (configurable
  via `config_attr=`) so reads off other types — a dataknobs `Config`, a
  dict — are not false-flagged. Does not instantiate the consumer, so
  optional-dependency consumers (provider SDKs, asyncpg) are audited
  without those installed.
- `dataknobs_common.testing.assert_structured_config_roundtrip(cfg)`
  — property assertion that `type(cfg).from_dict(cfg.to_dict()) == cfg`.
  Holds for flat configs and for nested configs alike: `to_dict`
  recurses via `asdict` and `from_dict` recurses back into the matching
  field types, so the two are symmetric for every statically-typed
  nesting shape (no `_normalize_dict` override required for nesting).
  Eliminates per-consumer round-trip boilerplate.
- Collaborator injection on `StructuredConfigConsumer`. The
  construction contract distinguishes *config* (scalar knobs, nested
  sub-configs — flows through `CONFIG_CLS` onto `self.config`) from
  *injected collaborators* (objects the orchestrating parent supplies:
  a shared knowledge base, a bot's main LLM, a pre-built store). The
  classmethod entry points accept collaborators through a keyword
  channel distinct from config — `from_config(config, **components)`
  and `from_config_async(config, **components)` — landing them on the
  read-only `self.components` mapping (never folded into
  `self.config`); the async `_ainit` hook receives them as keyword
  arguments through signature-aware delivery — a hook gets the
  collaborators it declares (or all, when it declares `**kwargs`), so a
  no-arg or narrowly-typed override is never crashed by an undeclared
  injected collaborator (which stays reachable on `self.components`). A
  consumer that consumes a collaborator declares it keyword-only with a
  default — `_ainit(self, *, <name>=None)` — so the zero-injection path
  is safe. The collaborator-free call sites (`from_config(config)`,
  `cls(config)`) are unchanged. `from_components(config=None,
  **collaborators)` covers the dual-input shape — assemble directly from
  pre-built collaborators (binding them via the `_adopt_components` hook
  and setting `self._prebuilt`) instead of building from config — so a
  parent that already holds fully-built children can wire an object
  graph without each class hand-rolling a config-vs-collaborators
  constructor. Called without a `config` snapshot against a `CONFIG_CLS`
  that has required fields, it raises a clear `ValueError` naming the
  class and the remedy rather than a cryptic dataclass `TypeError`.
- `PluginRegistry.create_async(key=None, config=None, **kwargs)` — the
  async counterpart to `create()`. Identical key resolution and factory
  lookup (both share an extracted `_resolve_factory` prologue), but the
  factory result is awaited before the `validate_type` guard runs, so
  the guard checks the resolved instance rather than a coroutine.
  Prefers a `from_config_async` classmethod when present, else awaits an
  awaitable `from_config`/factory result; a purely synchronous factory
  works unchanged. Lets registries dispatch asynchronously-constructed
  plugins (eager-connecting backends, LLM-warmed components,
  ingest-on-build knowledge bases) with the type guard intact.
  `assert_structured_config_consumer` gains a collaborator-hook check:
  an overridden `_ainit` / `_adopt_components` that names parameters
  must declare them keyword-only with defaults, so the framework's
  component delivery is safe and the zero-collaborator path cannot
  crash on a required positional.
- `dataknobs_common.events.config` module — structured config
  dataclasses for every event bus backend: `MemoryEventBusConfig`,
  `RedisEventBusConfig`, `PostgresEventBusConfig`,
  `SqsEventBusConfig`. Each is a frozen `@dataclass` with a
  `from_dict(config: dict)` classmethod and is the single source of
  truth for available kwargs on its backend. Mirrors the
  `LLMConfig` / `RateLimiterConfig` / `RetryConfig` /
  `VectorConfig` pattern used elsewhere in dataknobs. Adding a new
  ctor knob is a dataclass-field addition; the registry factory
  consumes the dict wholesale via `from_dict`, eliminating the
  per-factory allowlist edits that previously caused silent drift.
- `<EventBus>.from_config(config: dict | <EventBus>Config)`
  classmethod on every event bus — the recommended programmatic
  construction path alongside the existing kwarg-positional and
  typed-config init shapes. A config of the wrong `StructuredConfig`
  subclass raises a clear `TypeError` (naming the expected and received
  type) rather than an opaque error.
- `<EventBus>.config` property on every event bus — read-only access
  to the underlying typed config dataclass. Pairs with the new
  `SqsEventBus.require_topic_attribute` shortcut property that maps
  to `bus.config.require_topic_attribute` (kwarg name = config-dict
  key = property name = CHANGELOG vocabulary, single token across
  the public API).
- `dataknobs_common.testing.assert_dataclass_config_matches_ctor`,
  `assert_factory_kwargs_match_ctor`,
  `assert_ctor_reads_documented_keys` — structural drift-guard
  helpers, one per factory-pattern shape used in dataknobs
  registries. Per-registry parity tests in `dataknobs-common`,
  `dataknobs-data`, and `dataknobs-llm` import these to assert that
  every registered factory's ctor surface is reachable from the
  documented config dict.

### Fixed
- `sanitize_for_json` / `validate_json_safe` now treat `Enum` members as
  representable, normalising them to `.value` (recursively) instead of the
  prior inconsistent handling: a plain `Enum` was silently **dropped**
  (data loss — e.g. an enum stored in persisted wizard `state.data`), while
  `IntEnum` / `StrEnum` slipped through the primitive gate and leaked the
  enum *instance* into the supposedly JSON-safe output. Both kinds now
  collapse to a plain `str` / `int`; an enum whose `.value` is itself
  non-representable is still dropped / flagged, since the value is recursed.
- `create_event_bus({"backend": "sqs", "require_topic_attribute":
  False, ...})` now forwards the flag to `SqsEventBus`. Previously
  the registry factory's explicit-allowlist enumeration dropped the
  parameter, so the config-driven entry point silently received the
  constructor default `True` regardless of the config dict. Direct
  `SqsEventBus(...)` callers were unaffected. The new
  structured-config refactor removes this drift mode entirely:
  every kwarg is a dataclass field consumed wholesale by
  `from_dict`, so future ctor additions propagate through the
  registry without per-knob factory edits.

### Changed
- Event-bus backends (`InMemoryEventBus`, `RedisEventBus`,
  `PostgresEventBus`, `SqsEventBus`) now inherit from
  `StructuredConfigConsumer[<Backend>EventBusConfig]` and declare
  `CONFIG_CLS`. Each backend's typed config dataclass inherits from
  `StructuredConfig`, so its `from_dict` is auto-derived rather than
  hand-rolled; `PostgresEventBusConfig` keeps a `_normalize_dict`
  override that routes through
  `normalize_postgres_connection_config`. All documented construction
  shapes are preserved byte-for-byte (typed config, dict via
  `config=`, `from_config`, loose kwargs, `PostgresEventBus`'s legacy
  positional `connection_string` / `channel_prefix`); construction
  dispatch (typed config vs. dict vs. loose kwargs) is handled once by
  the inherited `StructuredConfigConsumer.__init__` rather than per
  backend.
- `dataknobs_common.testing.assert_dataclass_config_matches_ctor` and
  `assert_factory_kwargs_match_ctor` now recognise a ctor that
  declares `**kwargs` (the `StructuredConfigConsumer` pattern) and
  treat all dataclass fields as accepted by construction. This
  prevents false-positive drift reports against consumers that route
  every field through the variadic into `from_dict`. Behaviour
  against hand-rolled ctors that enumerate each kwarg is unchanged.
- The four `_create_*_bus` registry factories collapse to one-line
  `cls.from_config(config)` wrappers. Behaviour is unchanged for
  every existing caller; the public `create_event_bus(...)` entry
  point is unmodified. Every existing call shape continues to work:
  `SqsEventBus(queue_url=...)` (loose kwargs),
  `SqsEventBus(SqsEventBusConfig(...))` (typed),
  `SqsEventBus.from_config({...})` (factory classmethod),
  `create_event_bus({"backend": "sqs", ...})` (registry factory).
  Mixing a typed config with loose kwargs raises `TypeError` —
  ambiguity is surfaced loudly rather than resolved by implicit
  precedence.
- `PostgresAdvisoryLock` exposes a typed `PostgresLockConfig` (new,
  exported from `dataknobs_common.locks`) via a read-only `lock.config`,
  and is a `StructuredConfigConsumer[PostgresLockConfig]`.
  `PostgresLockConfig` is a `StructuredConfig` whose `_normalize_dict`
  routes every input shape through
  `normalize_postgres_connection_config(require=True)` — the same
  canonical DSN resolution `PostgresEventBus` uses (`connection_string`,
  individual host/port/database/user/password keys, `DATABASE_URL`,
  `POSTGRES_*` env-var fallbacks) — and lists `connection_string` in
  `_SENSITIVE_FIELDS`, so the password-bearing DSN is masked as `'***'`
  in `repr(config)`. Construction shapes: legacy positional
  `PostgresAdvisoryLock(connection_string=...)`, loose dict
  `PostgresAdvisoryLock(config={...})`, typed
  `PostgresAdvisoryLock(config=PostgresLockConfig(...))`, and
  `PostgresAdvisoryLock.from_config(...)`; the `_create_postgres_lock`
  registry factory is a one-line `from_config(config)` wrapper. Mixing a
  typed config with the legacy positional raises `TypeError`. Lock
  semantics (session-scoped `pg_advisory_lock`, the `blake2b` key
  mapping, the connect/wait timeout policy) are unchanged.
- `RetryConfig`, `RateLimit`, and `RateLimiterConfig` are now
  `StructuredConfig` subclasses — they gain `from_dict()` / `to_dict()`
  and symmetric round-tripping, including `RateLimiterConfig`'s nested
  `default_rates: list[RateLimit]` and `categories: dict[str,
  list[RateLimit]]` shapes, which rebuild into typed `RateLimit`
  instances through the base recursion (no `_normalize_dict` override).
  `RetryConfig` and `RateLimiterConfig` are now frozen (immutable);
  construct a modified copy with `dataclasses.replace(...)`. `RateLimit`
  was already frozen. Field names, defaults, and all existing
  constructor call shapes are unchanged. `RetryConfig.to_dict()` on a
  config carrying live callable hooks (`retry_on_result`, `on_retry`,
  `on_failure`) or exception types remains an in-process dict (those
  fields round-trip by object identity) and is not JSON-serializable —
  matching the pre-existing semantics of those runtime-hook fields.

## v1.3.14 - 2026-05-20

### Added
- `dataknobs_common.testing.get_localstack_endpoint(host=None, port=None) -> str` —
  public helper that resolves the LocalStack edge endpoint URL
  (e.g. `http://localhost:4566`) suitable for `endpoint_url=` in
  `boto3` / `aioboto3` clients. Pairs with `is_localstack_available`:
  both share a single resolution chain (explicit args →
  `LOCALSTACK_ENDPOINT` → `AWS_ENDPOINT_URL` →
  `LOCALSTACK_HOST` / `LOCALSTACK_PORT` → Docker-aware default).
  Scheme-less env values fall through to defaults rather than emit a
  malformed URL. Consumer copies of the resolution helper can now
  delete in favour of this one.
- `dataknobs_common.testing.ensure_localstack_s3_bucket(bucket, endpoint=None, *, region="us-east-1")` —
  async helper that idempotently creates an S3 bucket on a LocalStack
  edge endpoint (head-then-create; swallows the
  `BucketAlreadyOwnedByYou` / `BucketAlreadyExists` race a concurrent
  setup may produce). Lazy-imports `aioboto3`; install the `sqs`
  extra to pull it in.
- `dataknobs_common.testing.localstack_fixtures` pytest11 plugin
  (auto-discovered by any package depending on `dataknobs-common`):
  `localstack_endpoint` (session-scoped str) and
  `make_localstack_s3_bucket` (factory fixture). Consumers wire a
  per-test bucket with
  `yield from make_localstack_s3_bucket("my-bucket")`. The fixture
  ensures the bucket exists before the test runs and yields a config
  dict (`bucket`, `endpoint_url`, `region`, `access_key_id`,
  `secret_access_key`) shaped for spread into a dataknobs S3 backend
  constructor. No teardown — LocalStack persistence handles the
  bucket's lifetime; tests still wipe object contents themselves.
- `SqsEventBus.require_topic_attribute` constructor parameter
  (single-topic bridge mode). When set to `False`, messages arriving
  on the queue without the configured topic attribute are dispatched
  to the bus's single subscription instead of being released back to
  the queue. Use this mode for queues fed by AWS-native event sources
  that cannot set arbitrary SQS message attributes (EventBridge → SQS
  targets, S3 → SQS bucket notifications, raw SNS → SQS delivery).
  The bus is dedicated to a single topic — `subscribe()` raises
  `ValueError` if a second subscription is attempted in this mode.
  Default remains `True` — existing consumers see no behaviour
  change. Message bodies that are valid JSON but not
  `Event.to_dict()`-shaped are delivered as synthesised
  `Event(type=EventType.CUSTOM, topic=<the subscription's topic>,
  payload=<decoded body>, event_id="sqs:<MessageId>",
  metadata={"sqs_message_id": ..., "sqs_synthesised": True})` events
  with one WARNING log per synthesis. The `event_id` is derived from
  the stable SQS `MessageId` so handlers can key idempotency on it
  across at-least-once redeliveries.

### Changed
- `is_localstack_available()` now delegates endpoint resolution to
  `get_localstack_endpoint` and gains Docker-aware host detection.
  Inside a container (`/.dockerenv` or `DOCKER_CONTAINER` set), with
  no `LOCALSTACK_*` / `AWS_ENDPOINT_URL` env var configured, the
  probe targets `localstack:4566` instead of `localhost:4566`.
  Matches the existing precedent in `postgres_connection_params` /
  `elasticsearch_connection_params`. All other env-driven paths are
  unchanged.

## v1.3.13 - 2026-05-18

### Added
- `dataknobs_common.testing.postgres_fixtures` gains two pytest11
  fixtures (auto-discovered by any package depending on
  `dataknobs-common`; dev/test only — no runtime/consumer
  propagation): `make_pgvector_test_table` — a factory mirroring
  `make_postgres_test_db` that yields a per-test `PgVectorStore`
  config dict and **drops the table before yielding** (the pre-drop
  defeats the `CREATE TABLE IF NOT EXISTS` dimension shadow a killed
  prior session can leave behind) as well as on teardown; and
  `_sweep_orphan_test_tables` — a session-scoped autouse sweep of
  leaked `public.test_*` tables that is fail-closed and opt-in (no-op
  unless `DK_SWEEP_ORPHAN_TEST_TABLES=true`, refuses unless the
  connected DB name is on a test-DB allowlist, drops per-table in
  autocommit so a large leaked backlog cannot exhaust
  `max_locks_per_transaction`).
- `dataknobs_common.testing.requires_real_postgres` — a pytest skip
  mark for behavioural tests that need a live Postgres: skips unless
  the server is reachable, `TEST_POSTGRES=true`, and `asyncpg` is
  installed. A single shared gate for opt-in real-Postgres tests
  across packages (no per-file re-derivation).
- `pytest-randomly` is now a dev/test dependency (root
  `[dependency-groups] dev`; no runtime/consumer propagation). Test
  order is randomized each run and the seed is printed in the pytest
  header; `bin/test.sh` notes the replay/disable flags
  (`--randomly-seed=last`, `--randomly-seed=<N>`, `-p no:randomly`) and
  its `--help` documents them. Reproducible-order is the general
  lever for order-dependent flakes.
- `dataknobs_common.events.event_bus_backends` — a registry-extensible
  plugin point for `create_event_bus()`. Out-of-tree consumers register
  a custom `EventBus` backend
  (`event_bus_backends.register("name", factory)`, where a factory is
  `Callable[[dict], EventBus]`) and select it via
  `create_event_bus({"backend": "name", ...})` without forking
  DataKnobs. Exported from `dataknobs_common.events` along with the
  `EventBusFactory` type alias. The built-in `memory`/`postgres`/`redis`
  backends and the `create_event_bus()` signature are unchanged.
- `dataknobs_common.events.SqsEventBus` — an AWS SQS-backed `EventBus`
  (the built-in `"sqs"` backend). Single queue with the topic carried
  in a configurable message attribute (default `"topic"`); subscribers
  long-poll and filter by exact match. At-least-once delivery —
  handlers must be idempotent; a handler that raises is not acked and
  the message is redelivered after the queue's visibility timeout.
  FIFO queues (`queue_url` ending `.fifo`) get per-topic
  `MessageGroupId` ordering. Wildcard `pattern` subscriptions are
  unsupported and raise `NotImplementedError`. Selectable via
  `create_event_bus({"backend": "sqs", "queue_url": ...})`. Requires
  the optional `aioboto3` dependency: `pip install
  'dataknobs-common[sqs]'`; it is lazy-imported, so the base install
  stays dependency-free and importing `dataknobs_common.events` never
  pulls `aioboto3` (the top-level `SqsEventBus` symbol is a PEP 562
  lazy export). Added the `requires_localstack` pytest marker and
  `is_localstack_available()` probe (`dataknobs_common.testing`) for
  gating the real-LocalStack behavioural tests.
- `postgres` and `redis` optional-dependency extras
  (`pip install 'dataknobs-common[postgres]'` /
  `'dataknobs-common[redis]'`) pulling `asyncpg` / `redis`. `[postgres]`
  serves `PostgresEventBus`; `[redis]` serves both `RedisEventBus` and
  the pyrate Redis-bucket rate limiter. These complete the optional
  EventBus-backend install matrix alongside `[sqs]`; the base install
  remains `dependencies = []` (all three drivers stay lazy-imported).
  The backends' `ImportError` guidance now points at the extra.
- `dataknobs_common.locks` — distributed lock abstraction; the third
  member of the concurrency-primitive set alongside `RateLimiter` and
  `EventBus`. A `@runtime_checkable` `DistributedLock` protocol
  (`acquire`/`release`/`hold`/`close`; `acquire` returns `bool` and
  does not raise on timeout — lock contention is routine, not
  exceptional), an `InProcessLock` default (single-process, zero
  dependency, reference-count evicted key map so it cannot leak; also
  the testing construct — use instead of mocking a lock), and a
  registry-extensible `create_lock()` factory backed by the
  `lock_backends` registry. Out-of-tree consumers register a custom
  cross-replica backend (`lock_backends.register("name", factory)`,
  factory `Callable[[dict], DistributedLock]`) and select it via
  `create_lock({"backend": "name", ...})` without forking DataKnobs —
  the exact structural mirror of `event_bus_backends`. Exported from
  `dataknobs_common.locks` and re-exported at the top-level
  `dataknobs_common` namespace along with the `LockFactory` type alias.
  Two backends are built in: `memory` (`InProcessLock`) and `postgres`
  (`PostgresAdvisoryLock` — session-scoped `pg_advisory_lock` on a
  dedicated connection per held key, cross-replica mutual exclusion for
  every process on the same database). The Postgres backend resolves
  its DSN through the shared `normalize_postgres_connection_config`
  (same path as `PostgresEventBus`: `connection_string`, individual
  keys, `DATABASE_URL`, `POSTGRES_*` env), maps the opaque key to a
  signed 64-bit id via `blake2b` (upgrade-stable, unlike Postgres
  `hashtext`), is liveness-safe (a crashed holder's session death frees
  the lock) and explicitly not a fencing token. `asyncpg` is the
  existing optional `postgres` extra, lazily imported, so
  importing `dataknobs_common.locks` stays dependency-free and the base
  install remains `dependencies = []`. An unknown backend raises
  `ValueError` listing the registered backends (including
  consumer-registered ones).

### Changed
- `compute_backoff_delay()` is now a public pure function in
  `dataknobs_common.retry` (also re-exported from the top-level
  `dataknobs_common` namespace). It encapsulates the back-off delay math
  for every `BackoffStrategy` (FIXED/LINEAR/EXPONENTIAL/JITTER/
  DECORRELATED) including the `max_delay` cap. `RetryExecutor` is
  unchanged for callers — it now delegates its internal delay
  computation to this function so the math has a single home shared with
  the internal event-bus supervised-loop helper.
- The `SqsEventBus` and `RedisEventBus` listener loops now back off with
  exponential delay **plus jitter** and **escalate** under sustained
  failure (capped), instead of a flat 1-second retry. A broker/region
  blip no longer makes every listener (across replicas) wake on the same
  1-second boundary and re-hammer a degraded backend in lockstep; a
  recovered listener resets to the base delay. Both backends now share a
  single internal supervised-loop helper, so back-off behaviour is
  consistent and has one home.
- `create_event_bus()` now resolves backends through
  `event_bus_backends` instead of a sealed `if/elif` chain. Behaviour is
  identical for the three built-in backends; the unknown-backend
  `ValueError` now lists all registered backends (including
  consumer-registered ones) instead of a hard-coded
  `memory, postgres, redis`.

### Fixed
- `PostgresEventBus` now reconnects a dropped dedicated LISTEN
  connection. Previously, if that connection failed the notification
  callback simply stopped firing and the bus **silently stopped
  delivering events** with no error surfaced to subscribers. A
  supervised watchdog now probes the LISTEN connection's liveness and,
  on a drop, re-opens it and re-registers every active channel, so
  delivery resumes.
- `RedisEventBus` now re-establishes its pub/sub connection on
  connection loss instead of retrying a dead one forever. Each listener
  iteration owns rebuilding the pub/sub and re-subscribing every active
  channel and pattern before reading, so delivery resumes after a
  dropped connection.
- `SqsEventBus` no longer starves a topic's consumer on a shared
  single queue. A subscriber that receives a message for a *different*
  topic now returns it to the queue immediately (visibility reset to 0)
  instead of leaving it hidden for the full visibility timeout.
  Previously, with multiple topic subscribers on one queue, a
  subscriber could repeatedly receive-and-park another topic's message,
  delaying or starving the subscriber that actually handles it; the
  release is best-effort and never disrupts the poll loop.

## v1.3.12 - 2026-05-09

### Added
- `dataknobs_common.metadata.enforce_immutable_keys` — primitive for
  "layered-merge with a designated immutable source for some keys."
  Used by `VectorMemory` (tenant-scope enforcement), `RAGKnowledgeBase`
  (chunk-text protection), and the markdown chunker (node-classification
  protection). Mutates and returns the merged target dict; emits a
  WARNING when a caller-supplied value differed from the source value
  for an immutable key, naming the key. Re-exported from the top-level
  `dataknobs_common` namespace. See the `dataknobs-bots` and
  `dataknobs-xization` 0.x changelog entries for the consumer-side
  fixes built on this helper. The helper's caller-vs-source equality
  check is array-safe: numpy arrays, lists, and other non-scalar
  values do not raise `ValueError` from element-wise comparison's
  ambiguous truth value.
- `dataknobs_common.config_loading` module with `find_config_file()`,
  `load_yaml_or_json()`, and `parse_yaml_or_json()` helpers, plus a
  `ConfigLoadError` exception hierarchy
  (`ConfigParseError`, `ConfigShapeError`,
  `ConfigUnsupportedFormatError`, `ConfigYAMLNotInstalledError`).
  Consolidates the YAML/JSON file→dict and bytes→dict
  parse-and-validate chain previously duplicated across nine sites
  in five packages (`dataknobs_config`, `dataknobs_xization`,
  `dataknobs_fsm`, `dataknobs_bots`, `dataknobs_llm`). PyYAML is
  lazy-imported — no hard dependency added to `dataknobs-common`.
  `find_config_file` adds a leading dot automatically when callers
  pass extensions without one (`"yaml"` → `".yaml"`).
  `parse_yaml_or_json` wraps `UnicodeDecodeError` from non-UTF-8
  byte input as `ConfigParseError`, so consumers reading from
  binary backends never see the stdlib decode error leak past the
  helper. The helpers are also re-exported from the top-level
  `dataknobs_common` namespace.

## v1.3.11 - 2026-04-29

### Test Infrastructure
- `dataknobs_common.testing` is now a package (was a single file). All
  existing imports continue to work unchanged via re-exports from
  `__init__.py`.
- New `dataknobs_common.testing.postgres_fixtures` pytest11 plugin
  exposing shared session-scoped `postgres_connection_params` /
  `ensure_postgres_ready` fixtures plus a `make_postgres_test_db(prefix)`
  factory fixture and a `wait_for_postgres()` helper. Consumers wrap the
  factory with a thin per-prefix fixture (e.g. `yield from
  make_postgres_test_db("test_records_")`) instead of duplicating
  `wait_for_postgres` / connection params / database creation /
  table-cleanup boilerplate. Lazy `psycopg2` import — no hard dep added
  to `dataknobs-common`.
- New `dataknobs_common.testing.elasticsearch_fixtures` pytest11 plugin
  exposing parallel `elasticsearch_connection_params` /
  `ensure_elasticsearch_ready` fixtures plus a
  `make_elasticsearch_test_index(prefix)` factory fixture and a
  `wait_for_elasticsearch()` helper. Lazy `requests` and
  `dataknobs_utils.elasticsearch_utils` imports. Index-cleanup teardown
  tightened from a bare `except Exception: pass` to specific
  `ConnectionError` / `ValueError` swallowing with `logger.warning` —
  unexpected exceptions now propagate.
- Both plugins are registered as pytest11 entry points in
  `pyproject.toml`, so any package depending on `dataknobs-common`
  automatically gets the fixtures via pytest plugin discovery — no
  consumer-side `conftest.py` imports required.

## v1.3.10

### Added
- `normalize_postgres_connection_config` — canonical postgres connection
  config normalizer used by every postgres-using construct in dataknobs
  (PgVectorStore, Sync/AsyncPostgresDatabase, PostgresPoolConfig,
  PostgresEventBus). Accepts `connection_string`, individual host/
  port/database/user/password keys, `DATABASE_URL` env var,
  `POSTGRES_*` env vars, and values from `.env` / `.project_vars`
  files (when `python-dotenv` is installed). Explicit config always
  wins over env; individual keys always override the same field from
  a `connection_string`.

### Changed
- `PostgresEventBus` now accepts the unified config dict (individual
  keys, env-var fallbacks) in addition to the legacy positional
  `connection_string` argument. `create_event_bus({"backend":
  "postgres", ...})` passes the full config through unchanged.
