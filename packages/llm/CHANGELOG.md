# Changelog

All notable changes to the dataknobs-llm package will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added

- **`LLMConfig.allowed_destinations`: the only hosts a provider may send text
  to.** Entries are `"local"`, a host name or address, `"*.example.com"`, or an
  IP range. Every host on a request's route must be covered, including the one
  an Ollama server forwards a cloud model to and the regions a Bedrock inference
  profile may use; a route that is not known is refused. The refusal is
  `DestinationNotAllowedError` (an `OperationError`, exported from
  `dataknobs_llm`), raised by `initialize()` for a server outside the list and
  otherwise before the request. With a limit set, redirects are not followed,
  and an Ollama reply that says it was made outside the list is withheld. No
  per-call setting can widen it. `create_embedding_provider` (in either form),
  `SchemaExtractor.from_config` and the FSM LLM resources carry it. A custom
  provider declares `enforces_allowed_destinations` to accept one, and is
  refused at construction otherwise; a subclass of a built-in provider that
  overrides a sending method declares it again. Unset, nothing changes.

- **`LLMStreamResponse.final_from(response, *, delta="")`: a stream's final
  chunk built from the whole answer.** It copies `model`, `usage`,
  `finish_reason`, `truncated`, `tool_calls`, `cost_usd` and a copy of
  `metadata` from an `LLMResponse`. Every provider builds its final chunk this
  way, so a stream reports what `complete` returns for the same call.

- **Ollama keeps where a reply's time went.** `metadata` carries
  `total_duration`, `load_duration`, `prompt_eval_duration` and
  `eval_duration` (nanoseconds), and `prompt_eval_cached_count` (prompt tokens
  served from the server's cache, which `usage["prompt_tokens"]` includes),
  under Ollama's own names. A field the server does not send is `None`. They
  are on the buffered response and on a stream's final chunk.

- **OpenAI keeps `system_fingerprint`** in `metadata`, buffered and streamed,
  when the server sends one.

- **`get_model_build(model=None)`: which build of a model a provider serves.**
  A `ModelBuild` (`digest`, `family`, `parameter_size`, `quantization`,
  `format`, `size_bytes`, each `None` when unknown), read from the new `build`
  facet of `ModelProfile`. Ollama reports it from `/api/tags`; OpenAI,
  Anthropic, Bedrock and HuggingFace answer `None`, since none reports a build
  outside a response. `model_profile_overrides` may pin one for any provider,
  and a pinned build outranks the one the server reports. The build is
  resolved by exact model id only (`EXACT_MATCH_FACETS`), never from a sibling
  tag or a family alias: a request for a tag that is not installed has no
  build. Each built-in source takes a `canonical_id=` argument saying which
  ids are the same model. `ModelBuild` is exported from `dataknobs_llm` and
  `dataknobs_llm.llm`.

- **`refresh_model_metadata()` on every provider**: re-reads its live
  model-metadata sources now, ignoring the TTL, and never raises. Ollama polls
  `/api/tags` and `/api/show`, Anthropic its Models API
  (`refresh_model_limits()` remains, under its earlier name), and Bedrock its
  account catalog when `options["model_availability_live"]` is set. A provider
  with no live source does nothing. Read a build as
  `await provider.refresh_model_metadata()` followed by
  `provider.get_model_build()`.

- **A reply's reasoning is kept, in `metadata["thinking"]`.** Ollama,
  Anthropic, Bedrock and OpenAI-compatible servers return it apart from the
  answer, and every provider dropped it, so a model that reasons by default
  (Ollama's `qwen3`) spent its tokens on text no caller could read. A stream
  carries it in pieces, in `chunk.metadata["thinking"]` with an empty `delta`,
  and its final chunk has the whole. `metadata["thinking_redacted"]` is `True`
  when Anthropic or Bedrock sent some of it encrypted. `EchoProvider` streams a
  scripted `metadata["thinking"]` the same way. A provider writes the keys with
  `reasoning_metadata()` (`dataknobs_llm.llm.base`).

- **`get_thinking(model=None)`: how a model's reasoning is controlled.** A
  `ModelThinking` (`values`, what the control takes; `default`, what the model
  does when nothing is sent), read from the new `thinking` facet of
  `ModelProfile`. Ollama reports it from `/api/show`; the other providers answer
  `None` unless `model_profile_overrides` pins it. Resolved by exact model id
  only, and forwarded by every wrapper. Exported from `dataknobs_llm` and
  `dataknobs_llm.llm`.

- **`get_server_info()`: which server a provider sends its requests to.** A
  `ServerInfo` (`kind`, `endpoint`, `host`, `version`, `region`), on every
  provider and forwarded by every wrapper. It is read from the client in use, so
  an address the OpenAI, Anthropic or AWS client took from the environment is
  the one reported, and any user name, password, query and fragment in it is
  removed. Ollama adds its release, from
  `/api/version`, as of the last refresh; Bedrock adds its region. OpenAI,
  Anthropic and Bedrock answer `None` before `initialize()`. Exported from
  `dataknobs_llm` and `dataknobs_llm.llm`.

- **`get_route(model=None)`: every host a request for a model reaches, in
  order.** An Ollama cloud model adds the host its server forwards to, and a
  Bedrock model another region may serve adds
  `"bedrock-runtime.*.amazonaws.com"`. `None` means the route is not known: an
  Ollama model the server's listing does not name, a refresh that failed, or a
  client not yet built.
  `EchoProvider` answers `("local",)`. A custom provider implements
  `_detect_server_info()`, and `_detect_route()` if its server passes requests
  on.

- **An Ollama cloud model says where it runs.** The server lists one beside the
  models it runs itself, and nothing told them apart. `ModelBuild` gains
  `remote_host` and `remote_model`, and a reply the server says it forwarded has
  them in `metadata`, buffered and on a stream's final chunk.

- **`ModelCapability.THINKING`**, for a model whose Ollama server reports it.
  The hosted providers do not declare it yet.

- **`LLMProvider.option_keys` and `option_key_readers()`: which provider
  reads which `options` key.** Each provider declares the `LLMConfig.options`
  keys it reads; `option_key_readers()` (`dataknobs_llm.llm.providers`) maps
  every declared key to the registered providers that read it, so a key can be
  checked against the whole set. A consumer provider declares its own, and is
  included once registered.

- **`GENERATION_FIELDS`, `LLMProvider.sent_config_fields` and
  `LLMProvider.unsent_config_fields()`**: the generation settings a provider
  may have no way to send, the ones each provider declares it sends, and
  which of a given set it does not.

- **`check_caller_payload(name, given, built)`** (`dataknobs_llm.llm.base`):
  checks a caller's raw vendor payload, such as an `extra_body`, and refuses
  one that names a field the provider builds.

- **`sdk_parameters(*methods)`** (`dataknobs_llm.llm.base`): the named
  parameters every given SDK method takes, the list a provider's
  `_placeable_wire_kwargs()` reads to decide which keyword arguments it can
  send.

- **`EchoProvider`'s call record carries `"runtime_config"`**, the config the
  call resolved to after its overrides and keywords, so a test can assert what
  a call would have sent.

- **`LLMConfig.prompt_overflow`: what a chat request does with a prompt
  longer than the window.** `"refuse"` (the default) raises
  `ContextLengthExceededError`; `"truncate"` lets the provider cut the
  prompt, logs one `WARNING` with the model and both counts (never the
  prompt) and sets `metadata["prompt_truncated"] = {"prompt_tokens": N,
  "context_window": M}` on the response, or on the final chunk when
  streaming. Honoured or refused by name, never ignored, as
  `embedding_overflow` is: Ollama and `EchoProvider` honour `"truncate"`;
  OpenAI, Anthropic, Bedrock and HuggingFace refuse it with
  `ValidationError` before any request. `LLMProvider.prompt_overflow_policy()`
  says which, and a wrapping provider answers from the provider it wraps. An
  unknown value is refused when the config is built. It is a per-call
  override (`ALLOWED_CONFIG_OVERRIDES`). Exported with `PromptOverflow` and
  `PROMPT_OVERFLOW_POLICIES`.
- **`ContextLengthExceededError.prompt_tokens` and `.context_window`**: the
  prompt's length and the window it was refused against, where the provider
  can state them (Ollama's chat refusal, `EchoProvider`); `None` otherwise.
  Both are optional keyword arguments, so constructing the error from a
  message alone still works.
- **Ollama `options["num_ctx"]`**: the window a chat request asks the server
  to load, a positive whole number (an `int` or a string of digits). Anything
  else is refused with `ValidationError` when the provider is built, or
  before a call is sent when it comes through `config_overrides`. With it
  set, `get_constraints().max_input_tokens` is the smaller of the model's
  trained window and `num_ctx`, so a budget read from it (ReAct's history
  compaction) matches the window the request runs in; the model profile's
  `context_window` still reports the trained window.
- **`EchoProvider` `options["prompt_window"]`**: a synthetic chat window,
  counted in words across the conversation. A longer conversation is refused
  under `"refuse"`, and under `"truncate"` answered from its last words and
  reported, so a caller that compacts on an overflow can be tested offline.
  Without it, Echo behaves as before. It and `options["embedding_window"]`
  must be positive whole numbers (an `int` or a string of digits), checked
  when the provider is built, as Ollama's `num_ctx` is.

- **A classifier config that does not fit its class names the classifier.**
  `create_intent_classifier` and `create_intent_classifier_async` raise the
  `PluginConfigError` a `PluginRegistry` builds for a refusal
  `StructuredConfig` wrote -- `"Failed to create plugin '<name>': <refusal>"`,
  with `key` in its `context` -- rather than unwrapping it to the bare
  refusal. It is still a `ValueError`, so an existing handler keeps catching
  it.

- **`LLMConfig.response_schema`: a JSON Schema the reply must satisfy.**
  `response_format="json"` asks for some JSON, and a model in JSON mode can
  answer in another shape: asked for a table as `{"columns", "rows"}`,
  `qwen2.5:7b` on Ollama repeated `"rows"` once per table row, which
  `json.loads` reads as the last row alone, or wrote cells as bare strings.
  A schema constrains generation instead, and is honoured or refused by
  name, never ignored, by the rule `embedding_overflow` set. Ollama sends it
  as the chat request's `format`, OpenAI as a `json_schema` response format,
  and Anthropic as `output_config.format`. Bedrock and HuggingFace refuse it
  with `ValidationError` before any request, and
  `LLMProvider.supports_response_schema()` (answered by a wrapping provider
  from the provider it wraps) says which is which. `EchoProvider` accepts
  one and returns its scripted reply unchanged. A schema wins where
  `response_format` is also set; a per-call `response_format` keyword
  argument is dropped with a warning. The value is checked when the config
  is built: a string, an empty mapping, or one that does not serialize as
  JSON raises `ValidationError`. It is a per-call override
  (`ALLOWED_CONFIG_OVERRIDES`).
- **`LLMConfig.response_schema_strict`** (default `True`): OpenAI follows a
  schema only as guidance unless it is sent `strict`, so it is, and strict
  mode accepts only a closed schema (every object with
  `additionalProperties: false` and every property `required`, as Anthropic
  also requires). Set `False` to send a schema strict mode rejects.
- **`LLMConfig.embedding_overflow`: an embedding provider can opt in to
  truncating an over-long text.** `"refuse"` (the default) raises
  `ContextLengthExceededError`; `"truncate"` embeds the opening window and
  logs a `WARNING` naming the model, the length the texts were cut to and
  their positions, never the texts. Every cut is counted, and past the first
  `EMBEDDING_TRUNCATION_POSITIONS_SHOWN` (10) positions the rest read "and N
  more", so a large batch logs one readable line. The policy's type,
  `EmbeddingOverflow`, and its values, `EMBEDDING_OVERFLOW_POLICIES`, are
  exported from `dataknobs_llm`. Any other value is a `ValidationError` when the config
  is built. Ollama and Echo honour both; OpenAI, HuggingFace and Bedrock
  refuse `"truncate"` by name on the first `embed()`, before any request,
  rather than ignoring it. Ollama asks for every text without truncation
  first, and under `"truncate"` resends only a text the server refused as too
  long, so the server's own refusal decides what was cut. The model's window
  could not: the server also cuts at `num_ctx` and at its micro-batch, which
  it does not report (`bge-m3`: 8192 reported, cut at 2048, Ollama 0.33.2).
  A cut is reported when the vector is computed; a cache serving it again
  does not report it again. The key is forwarded by the flat config form
  (`FLAT_EMBEDDING_PASSTHROUGHS`) as well as the nested one.
- **`LLMProvider.embedding_variant()`** names what, besides the model and the
  width, decides the vectors `embed()` returns: `"truncate"` under the opt-in
  on a provider that can truncate, and for Ollama `"api-embed"`
  (`"api-embed+truncate"`). A provider that refuses `"truncate"` names no
  variant for it, since it never produces such a vector.
  `LLMProviderEmbedder.model_id` appends it (`provider:model#variant`), and
  `CachingEmbedProvider` qualifies its cache identity with it
  (`model#variant@width`), so neither cache serves, and no staleness check
  accepts, a vector made one way where another was asked for.
- **`LLMProvider.embedding_overflow_policy()`** returns the configured policy
  when the provider can honour it and refuses it by name otherwise; every
  `embed()` calls it first. `CachingEmbedProvider`, `CapturingProvider` and
  `SyncProviderAdapter` answer both it and `embedding_variant()` with what they
  wrap, so a wrapper over a provider that can truncate does not refuse to, and
  a cache in the path does not change a vector's key.
- **`EchoProvider` has a synthetic embedding window**,
  `options["embedding_window"]`, counted in words, and honours both overflow
  policies against it, so the overflow path can be tested offline.

- **`create_embedding_provider`'s two dict formats are now a question a
  caller can ask, not a condition they have to restate.** Anything building
  that dict must put each value where the reader will look for it, which
  means predicting which of the two branches will be taken and which
  top-level keys survive. Both are now published: `reads_nested_embedding()`
  answers the first — a nested section is read only when it is non-empty
  **and** a dict, so an empty one and a non-dict one alike fall through to
  the legacy flat keys — and `FLAT_EMBEDDING_PASSTHROUGHS` is the second,
  the top-level keys the flat branch forwards. `create_embedding_provider`
  itself now reads both, so the published answer and the behaviour are one
  thing rather than two that agree today. `reads_nested_embedding` is a
  `TypeGuard`, so narrowing on it also types the section as the mapping it
  confirms.

### Fixed

- **A provider opens one client per event loop, and closes it.** Every async
  provider built a new client each time `initialize()` was called, so a second
  call, entering `async with` after one, or two callers starting it at once
  left a client open that `close()` never reached (an unclosed aiohttp session
  for Ollama and HuggingFace). A provider started on the running loop is now
  left as it is, and a caller arriving during a start waits for it. The client
  is also closed as its event loop shuts down, so a provider used under one
  `asyncio.run()` call and then another no longer leaks the first client.
  `CachingEmbedProvider` behaves the same. `close()` during a start waits for
  it and closes what it opened. A provider whose loop was closed without
  shutting down reports `is_initialized` false, since its client can no longer
  be used, so `CachingEmbedProvider` starts the provider it wraps again rather
  than reusing that client.

- **`LLMWorkflow.close()` closes every provider.** One whose `close()` raised
  left every later one open. Each is now closed, the first error is raised
  after all have been tried, and any later one is logged. A workflow running
  two executions at once also no longer hands the second a provider that is
  still starting.

- **`SqliteEmbeddingCache` opens one connection when opened twice at once.**
  Both calls connected, and the first connection, with its worker thread, was
  never closed. A connection whose table could not be created is now closed
  too.

- **`LLMProviderFactory` can be used as a config factory.**
  `create(**settings)` now builds a provider, as every other dataknobs factory
  does. `Config.get_instance` with `factory: dataknobs_llm.LLMProviderFactory`,
  and a `ConfigBindingResolver` the factory is registered with, call it that way
  and failed with a `TypeError` for every provider. `create(config, **kwargs)`
  is unchanged: there the keywords go to the provider's constructor.

- **An `LLMWorkflow` step is run under its own `model_config`.** Providers were
  reused by provider and model name alone, so a second step naming the same
  model got the first step's address, key, temperature and every other setting.
  A provider is now reused only for an equal config.

- **An empty `api_base` is no `api_base` for OpenAI and Anthropic.** An unset
  `${VAR:}` gives an empty string, which both SDKs took as the server's address,
  so every request failed. It now means the SDK's own default, as it already did
  for Ollama and HuggingFace.

- **A Bedrock embedding model is found behind every inference-profile prefix.**
  Only `us.`, `eu.`, `apac.` and `us-gov.` were known, so `embed()` refused
  a model under a newer one (`global.cohere.embed-v4:0`) as unsupported.

- **A streamed Ollama reply reports its tool calls.** The server sends them on a
  line of their own before the last one, and only the last was read, so
  `stream_complete(tools=[...])` returned no `tool_calls` and a finish reason of
  `"stop"` where `complete` returned the call.

- **Ollama's `options["think"]` is sent as given, or refused by name.** It was
  coerced to a boolean, so `"low"` was sent as `true`, and so was `"false"`. Now a
  level is sent as that level. **A configuration may need changing:** a value
  that is neither a boolean nor a level's name, such as `1` or a quoted
  `"false"`, raises `ValidationError` when the provider is built; write `true` or
  `false`. A value the model is known not to take raises it before the request,
  naming what the model takes. `False` is never refused, and nothing is refused
  for a model the server has not described.

- **A stream's final chunk carries `thinking_only`**, as the buffered response
  does, when the model spent its tokens reasoning and answered nothing. OpenAI,
  Anthropic, Bedrock and Ollama streams never set it. `_analyze_response` now
  runs on their whole streamed answer, so a subclass that overrides it is called
  for a stream too.

- **A wrapping provider answers what the provider it wraps answers.**
  `CachingEmbedProvider` and `CapturingProvider` forwarded `get_capabilities`
  but answered `get_constraints` and `get_pricing` from the base class (no
  ceiling, no window, no rejected params, no pricing), so a caller holding the
  wrapper read none of what the wrapped provider knew, and `estimate_cost`
  returned `None`. The synchronous adapter had neither method. All five profile
  accessors and `refresh_model_metadata()` now forward on all three;
  `profile_detection.PROFILE_ACCESSORS` lists them.

- **A bare Ollama name binds to its `:latest` tag.** With `gemma3:1b` and
  `gemma3:latest` both installed, `gemma3` bound to whichever the server
  listed first, which may be a different model from the one `ollama run
  gemma3` serves. It now binds to `gemma3:latest` when that is installed, and
  `initialize()` rewrites `config.model` to it; otherwise to another installed
  tag, as before. A registry path carrying a port
  (`registry.local:5000/team/model`) is no longer read as a tag.

- **A stream's final chunk reports what the same call returns buffered.**
  Before, each provider built its final chunk field by field, and most dropped
  something:
  - Ollama dropped all of `metadata`.
  - Anthropic dropped `usage` and `metadata`, and named the requested model
    rather than the snapshot that answered.
  - OpenAI named the requested model and never had `usage`.
  - Bedrock dropped `metadata` (`raw_finish_reason`).
  - `EchoProvider` dropped `cost_usd` and every `metadata` key except
    `prompt_truncated`.

- **An Anthropic config that sets `temperature` or `top_p` is sent.** The
  installed SDK's `messages.create` and `messages.stream` take neither as an
  argument, so such a request raised `TypeError` inside the SDK before
  reaching the API. A request parameter the SDK has no argument for now goes
  in `extra_body`, and the 400 drop-and-retry for a parameter a model rejects
  looks there too.

- **An Anthropic request with extended thinking no longer turns off the
  configured `temperature` for its model.** A 400 refusing a sampling
  parameter is retried without it; it was also remembered for the model for
  the life of the process, which under `thinking` dropped the setting from
  every later request without thinking. It is now remembered only when
  thinking was off: not requested, or `{"type": "disabled"}`.

- **Ollama sends `presence_penalty` and `frequency_penalty`.** Both are
  `LLMConfig` fields and both are Ollama request options, and the provider
  dropped them.

- **`DataknobsConversationStorage` keeps a backend's text out of its errors.**
  Each operation's `StorageError` quoted what the database driver raised, which
  can be its connection URL. The message names the type instead, `Failed to load
  conversation (ConnectionError)`, with the original on `__cause__`. A refused
  schema version, an unusable stored message and a missing conversation keep
  their words. `delete_conversations` let a backend's `ValueError` through
  unwrapped; it is a `StorageError` now, and only a call with no filter raises
  `ValueError`.

- **`create_intent_classifier` keeps a classifier factory's own words out of
  its errors.** It, and its async twin, unwrapped any `ValueError` off the
  registry's bounded error, so a consumer classifier factory refusing with
  the URL of the service it warms up against put that URL in the caller's
  message. A configuration problem still arrives as `ValueError`, as the
  shim has always promised: dataknobs' own refusals (an unknown name, a
  composite child spec that is not a mapping or names no `classifier:`, an
  empty composite) arrive word for word, and a consumer factory's
  `ValueError` arrives as a bounded `FactoryValueError` naming the
  classifier; so does a `ValidationError`, which is a `ValueError` only in
  that bounded form. Any other failure is bounded too. The factory's error is
  on `__cause__`.
- **A classifier factory's `ResourceError`, `TimeoutError`,
  `ConcurrencyError`, `SerializationError` or `ConfigurationError` now
  arrives as that family, bounded.** It used to arrive as an
  `OperationError`, and none of these is one, so an `except OperationError`
  around `create_intent_classifier` no longer catches them; catch the family,
  or `DataknobsError` for all of them. They keep their own HTTP status in an
  error policy (503, 504, 409, ...) rather than a masked 500.
  `LLMProviderFactory.create`'s unknown-provider refusal is marked as
  dataknobs' text, so it reaches a knowledge-base author through the bots
  helpers unchanged.

- **Grounding finds a whole word by the scanning rungs' boundary rule, not
  `\b`.** The enum, exact, boolean-keyword, array and number checks matched
  with `\b...\b`, which disagreed with word boundaries twice. Python's `\w`
  excludes combining marks, so `cafe` was grounded inside a decomposed
  `café`. And `\b` needs a word character on one side, so a value starting
  with punctuation was grounded only after a letter: `-5` was found in `x-5`
  and not in `set it to -5`. They ask
  `dataknobs_common.text.is_token_boundary` at both ends now, the rule value
  expansion uses too, so the two halves of the wizard's grounding agree.

- **An Ollama completion error no longer logs the conversation.** A non-200
  from `/api/chat` logged the whole request body at `ERROR`: every message,
  and any schema. It now logs the model, the message count and the request's
  keys beside the server's error text.
- **Ollama warns when a request sets a `format` and offers tools.** Measured
  on Ollama 0.33.2 with `qwen2.5:7b`: under a `format` (a schema or
  `"json"`), a model asked to use a tool writes the call as JSON text and
  makes none. The request is still sent as asked. `complete` and
  `stream_complete` now build their request body in one place
  (`OllamaProvider._build_chat_payload`), so the two cannot drift.
- **An over-long text sent to an Ollama embedding model raises
  `ContextLengthExceededError`**, where it raised `OperationError (HTTP 500)`.
  Ollama words an embedding overflow `the input length exceeds the context
  length`, which the shared overflow detection did not know; it joins the
  shared markers. The statuses read for a marker are now declared per
  provider in `_context_length_statuses` — `{400}` by default, and
  `{400, 413}` for `OllamaProvider`: `/api/embed` answers a text over the
  model's trained window with a 400, and one under it but over the server's
  micro-batch with a 413 (Ollama 0.40.11). The message stays
  free of the vendor's text, which remains on `__cause__`. **One change for
  existing code:** an `except OperationError` around `embed()` no longer
  catches an over-long text; `except ContextLengthExceededError` or
  `except ValidationError` does.

- **`OllamaProvider.embed` refreshes the server's model metadata**, as
  `complete` and `stream_complete` do, at the request boundary and TTL-gated.
  It never did, so a provider used only to embed never read `/api/show`: its
  capabilities came from the model-name heuristic and its context window was
  unknown until something called `refresh_model_metadata()`.

- **An Ollama completion model no longer claims `EMBEDDINGS`.** It was granted
  to every completion model because `/api/embeddings` accepted them;
  `/api/embed`, which `embed` now uses, answers them with a 501 (measured on
  Ollama 0.33.2 with `gemma3:1b` and `llama3.2:3b`). `EMBEDDINGS` now comes
  from the server's own `embedding` capability, or, on the name-based
  fallback, from an embedding-model name.

- **Ollama and HuggingFace read an embedding model's name the same way.**
  Each heuristic had its own vocabulary, and they disagreed. HuggingFace
  matched `embedding`, so `nomic-ai/nomic-embed-text-v1` was not an embedding
  model to it. Ollama matched `bge-` anywhere, so a `bge` reranker was granted
  `EMBEDDINGS`, and it did not know `e5`, `gte` or `instructor`. Both now call
  `is_embedding_model_name()` (`dataknobs_llm.llm.model_profile`). It matches
  `embed`, `sentence-transformers/`, `feature-extraction` and
  `paraphrase-multilingual` anywhere in a name, and `minilm`, `bge`, `gte`,
  `e5` and `instructor` as whole tokens, and it rejects any name holding the
  token `reranker`. A server that reports capabilities is still believed over
  the name.

- **`OllamaProvider.embed` refuses an empty text with `ValueError`**, naming
  its position, before any of the batch is sent. `/api/embed` answers `""`
  with a 200 and no vector (Ollama 0.33.2), which surfaced as a bare
  `IndexError`.

- **The FSM integration's functions declare the `context` their interfaces
  do.** All six of `fsm_integration.functions` --- `PromptBuilder`,
  `LLMCaller`, `ResponseValidator`, `FunctionCaller`, `ConversationManager`,
  `EmbeddingGenerator` --- omitted the `context` parameter that
  `ITransformFunction.transform` and `IValidationFunction.validate` declare.
  They ran when named in a config, whose resolved adapter reads the arity and
  passes the record alone, and failed when handed to an FSM by name through
  `custom_functions=`: a one-argument implementation was read there as an
  inline lambda and given a `StateDataWrapper` instead of the record. The
  registration door is fixed in `dataknobs-fsm` for implementations of a
  consumer's own; declaring the parameter is what makes these six agree with
  the interfaces they implement, which mypy had reported as an `override`
  incompatibility for each.

- **The synchronous provider adapter no longer raises inside a running event
  loop.** All six of `SyncProviderAdapter`'s async-reaching methods —
  `initialize`, `close`, `complete`, `stream`, `embed`, `validate_model` —
  reached their provider with `loop.run_until_complete`, which raises
  `RuntimeError: This event loop is already running` when the caller is
  already on a loop, and left an un-awaited coroutine behind with it. That is
  the case a synchronous wrapper exists to serve, and it was the case that
  failed. Each now runs its coroutine on a private `SyncLoopBridge` loop.
  `LLMResource` — the FSM integration's LLM resource, which holds one adapter
  per model — was unusable from async code for the same reason and is fixed
  with it. The adapter owns one daemon thread, named `dk-sync-llm-provider`,
  from the first call that reaches its provider until `close()`.
- **Abandoning a partially consumed sync stream now closes the provider's
  generator.** `SyncProviderAdapter.stream` drove a wrapper around the
  provider's async generator, and closing a wrapper does not close what it was
  iterating: `async for` has no implicit `aclose`, so the provider's generator
  merely lost its last reference and was finalized later by the event loop's
  async-generator hook — after the caller had moved on, and possibly not
  before the loop was torn down. Its `finally` is where a provider releases
  the HTTP response the stream was reading. The provider's generator is now
  driven directly, so breaking out of a stream closes it synchronously — and
  that holds after `close()` on a shared `bridge=` too, where there is no
  bridge teardown to drain it because the bridge belongs to someone else.
- **Tearing down an LLM resource releases the threads it allocated.** A
  `LLMResource` whose provider failed to `initialize()` kept the adapter that
  failed — it is recorded only after initialization succeeds, so `close()`
  could not reach it and the `ResourceError`'s traceback kept the finalizer
  from collecting it. A caller that caught the error and retried accumulated
  one daemon thread and two descriptors per attempt. `AsyncLLMResource.aclose()`
  closed the async provider and the rate limiter but never the adapters that
  the inherited synchronous `complete()` builds, leaking one per model key.
- **`VersionedPromptLibrary` can be constructed.** `AbstractPromptLibrary.reload`
  carried an `@abstractmethod` that its own docstring contradicted — *"This is
  optional… Default implementation does nothing."* The method shipped
  undecorated; a later lint sweep added the decorator and left the docstring
  standing. `VersionedPromptLibrary` is the one subclass that did not override
  `reload`, so it was abstract and every one of its twenty-odd methods was
  unreachable. The decorator is removed, with a per-line `# noqa: B027` naming
  the reason, and the class now has behavioural tests.
- **Listing system prompts no longer installs an event loop.**
  `VersionedPromptLibrary.list_system_prompts` opened by constructing an event
  loop and installing it thread-globally with `set_event_loop`, then never used
  or closed it — so calling it from a loopless thread left a live loop behind.
  Its sibling `list_user_prompts` does the same dict read with none of that.
- **Reloading a prompt library no longer empties it.** `FileSystemPromptLibrary`
  and `ConfigPromptLibrary` keep their whole content in the caches
  `BasePromptLibrary` manages — the listings answer from those caches — and
  both inherited a `reload()` that only *cleared* them. Reloading a filesystem
  library discarded every prompt and read nothing back, leaving
  `list_system_prompts()` empty. Each library now spells its own `reload()`
  over the mixin's shared `_reload_caches()`, and re-reads its source after
  clearing.
- **A prompt library's listings match what its getters answer.** Two defects in
  one walk. Deleting a prompt's last version left the version index holding its
  name against an empty list, so `list_system_prompts()` kept naming a prompt
  `get_system_prompt()` then answered `None` for. And a prompt name containing
  a `:` was dropped from its own listing: the index key is `f"{name}:{type}"`
  and the walk split on the *first* colon, putting the tail of the name into
  the type slot — such a prompt could be created and fetched but never listed.
- **A prompt template reflects a tag added after it was first read.**
  `VersionedPromptLibrary` converted each version to a template dictionary
  once and kept it in a cache nothing ever invalidated, so `tag_version`
  changed the store and not what `get_system_prompt` returned. The staleness
  hid itself while a manager handed back the object it held — the cached
  `tags` was the same list the tag was appended to, so it showed through for
  exactly the fields that were mutable. There is no cache; the conversion
  builds a dictionary from an object already in hand.
- **`get_events(limit=0)` returns no events.** It returned every one of them:
  the bound was applied under `if limit:`, where `0` is indistinguishable from
  "no limit given".
- **A store's protocol check accepts a wrapper and refuses a non-method.**
  It decided with `isinstance` against a `runtime_checkable` protocol, which
  answers two questions wrongly for a store: it cannot see a method reached
  through `__getattr__`, so the wrapper a consumer writes to log or trace a
  real store was refused — and refused naming *nothing*, every member being
  reachable after all; and it counts any member that is not `None` as present,
  so an attribute of the wrong type was accepted and failed later as
  `'int' object is not callable`. The verdict is now whether each member is
  callable, which is also what the message says.
- **Two assignments can no longer take each other's row.**
  `DatabaseVersionStore` keyed an assignment by joining the experiment and
  user ids with a colon, so experiment `a:b` with user `c` and experiment `a`
  with user `b:c` composed the same key and one silently overwrote the other.
  The experiment id is length-prefixed, and `load_assignment` finds the record
  by its fields as its plural sibling already did.
- **`delete_metrics` deletes every event or says why it could not.** It
  skipped any search result whose record id was absent and still reported
  success, which would have left the events behind for a backend that does not
  populate one. The deletes are also one batch rather than one call each.
- **The versioning module's quick start runs.** Both of its load-bearing
  lines failed: it imported `VersionedPromptLibrary` from
  `dataknobs_llm.prompts.versioning`, which does not export it, and then
  constructed it with `backend=`, which the constructor has never accepted. A
  reader following it got an `ImportError` and, on fixing that, a `TypeError`.
- **`AsyncPromptBuilder` no longer calls its prompt library on the event loop.**
  All three library reaches — the system-prompt fetch, the user-prompt fetch
  and the RAG-config fetch — ran synchronously inside `async def` bodies over
  an `AbstractPromptLibrary` the builder does not choose, so a library that
  read a file to answer stalled the builder's loop and every other task on it
  for the duration. The builder holds an `as_async` view privately and awaits
  it; `builder.library` is still the object that was passed, and the inherited
  synchronous helpers still answer over it.

### Changed

- **An `AsyncLLMProvider` subclass opens its client in `_open_client()`.** The
  base `initialize()` calls it once per event loop, and `close()` still calls
  `_close_client()`. A subclass that overrides `initialize()` keeps working as
  before, without the once-per-loop start. `initialize()` on a provider already
  started on the running loop now does nothing, where it used to open a new
  client; one whose client is open on another loop that is still running raises
  `ConcurrencyError`. `EchoProvider.init_count` counts starts, not calls.

- **Breaking: a key `LLMConfig` does not have is refused.** `from_dict`, and so
  `create_llm_provider`, `LLMProviderFactory`, `normalize_llm_config`, a nested
  `embedding` section and a provider built from a mapping, raises
  `ConfigFieldError` (a `ValueError`) naming the key and the likely field. It
  used to be dropped: a misspelt `allowed_destinations` was no limit, and
  `base_url` left requests going to the default server. `type`, `name`,
  `factory`, `class` and `backend` still pass. To migrate: rename `base_url` or
  `endpoint` to `api_base`, lift the `LLMConfig` fields out of a nested
  `parameters:` block to the top level, and delete any other key the error
  names, which had no effect.
  **A renamed key starts working**, so check the value it holds.

- **Breaking: `LLMResource` and `AsyncLLMResource` refuse a setting they do not
  read.** They took any keyword argument, so a misspelt `allowed_destinations`
  was no limit, `api_base` left requests going to the default server (the
  setting here is `endpoint`), and `temperature` did nothing. Each now raises
  `ConfigFieldError`. Read settings are `dimensions` and `allowed_destinations`,
  and `requests_per_minute` on the async one. To migrate: delete the key the
  error names, and give `temperature` or `max_tokens` with the call. **A
  subclass that reads settings of its own adds them to its
  parent's `CONFIG_KEYS`.**

- **Breaking: `SchemaExtractor.from_config` passes on every setting, and
  refuses a key that is neither `extraction_prompt` nor an `LLMConfig` field.**
  It read six and dropped the rest, so `max_tokens`, `timeout` or `options` in
  an extraction config did nothing. They now take effect. It also builds any
  registered provider, where it knew four; an unregistered one is still a
  `ValueError`, now worded "Unknown provider".

- **Streamed `model` is the model that answered.** OpenAI and Anthropic
  streams name the dated snapshot that served an alias, as `complete` already
  did. A bot's streamed turn now records the same `model` as a buffered one,
  and a streamed Anthropic or OpenAI turn carries its token `usage`.

- **An OpenAI stream sends `stream_options={"include_usage": True}`** and
  emits its final chunk once the stream has ended, after the usage chunk
  rather than on the chunk carrying `finish_reason`. Content on that chunk is
  delivered as an ordinary chunk first. An OpenAI-compatible server behind
  `api_base` must accept `stream_options`.

- **`EchoProvider`'s stream reports a scripted answer's `finish_reason` as
  given.** An empty answer with no finish reason used to end its stream with
  `"stop"`. It now reports `None`, as `complete` does.

- **Breaking: a keyword argument to `complete` or `stream_complete` means
  the same thing on every provider, and is honoured or refused by name.** A
  config field (`temperature`, `max_tokens`, `top_p`, `stop_sequences`,
  `seed`, `user_id`, `options`, `preset`, …) is a per-call override,
  validated and applied exactly as in `config_overrides`, and the provider's
  adapter places it in the vendor's wire form; `response_format` is one when
  it is `"text"` or `"json"`, and a vendor dictionary is sent as given.
  Anything else must be a parameter the vendor's request takes and the
  provider does not already build (OpenAI's `n`, Anthropic's `metadata` and
  `thinking`, Bedrock's `additionalModelRequestFields`, Ollama's
  `keep_alive`): the list is read from the vendor SDK or service model, so a
  parameter the SDK adds needs no change here. Any other name raises
  `ValidationError` naming it and what can be sent, before a request; a
  vendor's name for a config field (`stop`, `user`, `num_predict`,
  `max_completion_tokens`, `system`, …) is refused, naming the field to use
  (`stop=` on OpenAI becomes `stop_sequences=`, `user=` becomes `user_id=`).
  A config field set only when the provider is built (`system_prompt`) is
  refused as one, naming the per-call route: a message with role `system`.
  A raw vendor payload (OpenAI's and Anthropic's `extra_body`, Bedrock's
  `additionalModelRequestFields`) may add request fields but not one the
  provider builds, so Bedrock's configured `guardrailConfig` and the shaped
  sampling settings cannot be replaced per call. Previously Anthropic dropped
  every keyword, Bedrock placed `temperature` at the top level where Converse
  refuses it, HuggingFace and Echo ignored theirs, and OpenAI sent a
  misspelling to the vendor. A field given both as a keyword and in
  `config_overrides` with different values is refused. HuggingFace and
  `EchoProvider` take no vendor parameters, so a keyword there must be a
  config field; Echo applies the same check, so a test refuses what
  production would.

- **Breaking: a generation setting a provider cannot send is refused per
  call and warned about when configured.** Each provider declares the
  `GENERATION_FIELDS` its requests carry as `sent_config_fields`: all of them
  on OpenAI and Echo; Ollama all but `logit_bias`, `functions`,
  `function_call` and `user_id`; Anthropic and Bedrock `temperature`,
  `max_tokens`, `top_p` and `stop_sequences`; HuggingFace `temperature`,
  `max_tokens` and `top_p`. Another given for one call, as a keyword, in
  `config_overrides` or through a preset, raises `ValidationError` (a `seed`
  on Bedrock, say, which was ignored); one set in the provider's configuration
  is logged once as a warning when the provider is built. `response_format`
  is outside the check. A consumer provider that declares nothing is taken to
  send them all. `user_id` is now a per-call override too.

- **Breaking: `LLMConfig.response_format` is `"text"` or `"json"`.** Any
  other string, such as `"json_object"`, raises `ValidationError` where the
  config is built, cloned or overridden, instead of being held and acted on
  by no provider. A JSON shape is `response_schema`. The values are
  `RESPONSE_FORMATS` (`ResponseFormat`).

- **Breaking: Ollama forwards its runtime options and refuses ones it does
  not read.** `main_gpu`, `min_p`, `num_batch`, `num_gpu`, `num_keep`,
  `num_thread`, `repeat_last_n`, `repeat_penalty`, `top_k`, `typical_p` and
  `use_mmap` in `options`, configured or per call, now reach the server's
  request `options`; they were dropped. A name with an `LLMConfig` field
  (`temperature`, `top_p`, `seed`, `num_predict`, `stop`,
  `presence_penalty`, `frequency_penalty`) raises `ValidationError` naming
  the field to set; a name no registered provider reads raises with the
  closest known one, among them `mirostat`, `mirostat_tau` and
  `mirostat_eta`, which the server no longer recognises. A key another
  provider reads is accepted and logged once at INFO. A value of the wrong
  type, which the server answers with an error, raises `ValidationError`.

- **Breaking: an Ollama chat whose prompt is longer than the loaded window
  raises `ContextLengthExceededError`** (a `ValidationError`), from
  `complete` and from `stream_complete` before any chunk. It used to return an
  answer to whatever part of the prompt the server kept, because a chat
  request did not say `truncate`, and the server cuts silently when it is not
  told otherwise. Every chat request now sends `truncate: false`. To keep
  long prompts working, raise `options["num_ctx"]`, compact the history, or
  set `prompt_overflow="truncate"` to have them cut and reported. A refused
  prompt is logged at `DEBUG`, not `ERROR`, since the typed error is the
  signal. `truncate: false` covers the prompt only: a long *answer* can still
  run past the window, because the server shifts its context as it generates.
- **Ollama `stream_complete` with tools, on a model without tool support,
  raises `ToolsNotSupportedError`**, as `complete` does, where it used to
  raise a plain `ValidationError`.

- **Every aware timestamp the llm package writes reads
  `dataknobs_common.clock`**, so `use_clock` fixes it in a test: prompt
  versions, A/B experiments and usage metrics, the model-limits resource's
  verified date, and the wait until a provider's retry-after instant. No
  value changes. The naive local stamps (a conversation's `created_at` /
  `updated_at` and its nodes' `timestamp`, the prompt builders' rendered
  `timestamp`) are not reached.

- **BREAKING: `LLMConfig`, `ModelProfile`, `ModelPricing` and
  `HistoryRedaction` are no longer hashable**, as no `StructuredConfig` now is
  (see `dataknobs-common`). `ModelProfile`, `ModelPricing` and
  `HistoryRedaction` hashed before, with their defaults or always, and can no
  longer be dict keys or set members. Key by `fingerprint()` instead. A config can no longer be a dataclass field default either, since dataclasses refuses an unhashable default: write `field(default_factory=...)`.
  Equality is unchanged.

- **`OllamaProvider.embed` calls `/api/embed` instead of `/api/embeddings`,
  and every Ollama embedding identity changes with it.** The new endpoint
  returns unit-length vectors; `/api/embeddings` returned some models' at
  their raw norm (`nomic-embed-text` at about 22.6, `nomic-embed-text-v2-moe`
  at about 14.4; `mxbai-embed-large` was already 1.0). The directions are
  identical, so a cosine store is unaffected, but **a store under a euclidean
  or inner-product metric that holds `nomic` vectors must be rebuilt**: old
  and new vectors rank against each other wrongly. An Ollama embedder's
  `model_id` is now `ollama:<model>#api-embed`, so where that identity is
  recorded the change is noticed: a `SemanticIndex` an Ollama embedder built
  before reads as written by another model and warns once, a
  `VectorTextSynchronizer` re-embeds what it owns, and both embedding caches
  miss once. **Where it is not recorded, nothing notices:** `dataknobs-bots`'
  `RAGKnowledgeBase` and `VectorMemory` write no model identity beside their
  vectors, so a persisted one holding `nomic` vectors under a non-cosine
  metric must be rebuilt by hand. `truncate` is sent on every request, because
  `/api/embed` truncates unless told not to. A stated
  `dimensions` is still checked rather than forwarded. Measured on Ollama
  0.33.2.

- **Prompt libraries come in two flavours, and there are two named doors
  between them (breaking).** `AsyncPromptLibrary` joins `AbstractPromptLibrary`
  as the interface for a library that has to reach a store to answer, and
  `VersionedPromptLibrary` is the first implementation of it — its accessors
  are coroutines now, like the writers that populate it. The two protocols
  declare one surface member for member, with one stated difference:
  `get_metadata` is synchronous on both, because it answers from the library's
  own configuration rather than from its content. `as_async(library)` presents
  a synchronous library to an async consumer, offloading each call to a worker
  thread so a library that reads a file cannot stall the consumer's loop;
  `as_sync(library)` presents an async library to a `def` consumer, at the cost
  of a private event loop on a daemon thread and a calling thread blocked for
  the whole of every call. The asymmetry is the point: where a consumer can
  take the async library directly, that is always cheaper than `as_sync`.
  `as_sync` into `AsyncPromptBuilder` pays twice for one read — that builder is
  still typed to the synchronous interface and offloads through `as_async`
  itself, so the fetch crosses to a worker thread, blocks it on the bridge and
  crosses back — and the bridge it opens is one nothing downstream will close,
  because `AbstractPromptLibrary` declares no `close()`. Widening the builder
  to take either flavour is still open.

  Breaking on paper, vacuous in fact: `VersionedPromptLibrary` was abstract in
  every published version, so nothing has ever held one. `get_metadata` no
  longer reports `version_count` / `experiment_count` — they counted rows by
  reaching into two managers' private dictionaries, and counting rows in a
  store is a query, not metadata about a library. `base_library` now accepts
  either flavour, normalising a synchronous one through `as_async`, and is a
  property so that replacing it replaces what lookups reach; a library
  answering to neither protocol is a `TypeError` at the point it is set rather
  than an un-awaitable object surfacing from a later fallback. `VersionManager`
  gains `list_names(prompt_type)`, which is what the library's two listings
  walk now — they previously read the manager's private index and parsed its
  key format back.

- **`BasePromptLibrary` no longer stubs the interface it extends, and no
  longer declares it (breaking).** Eight `NotImplementedError` overrides stood
  in for the ABC's abstract methods — and to `abc` a stub is an
  implementation, so those eight switched off the construct-time check for
  every subclass: a library missing a method built fine and raised at the
  first call instead, which is the one moment its author is no longer
  watching. They are gone; `get_metadata`, the ninth and the only real one,
  stays. With them gone the class carries no interface at all, so it stops
  declaring one: it is a mixin holding caching, parsing and metadata, which is
  what lets a library of *either* flavour reuse it. `FileSystemPromptLibrary`
  and `ConfigPromptLibrary` name `AbstractPromptLibrary` themselves, so every
  `isinstance` check against them answers as before. A consumer subclassing
  `BasePromptLibrary` directly now names the flavour too, and a subclass
  missing a method is refused at construction, naming what it is missing.
  Flavour-neutrality reaches the members as well as the bases: the shared
  reloading is `_reload_caches()`, because a public `def reload` on the mixin
  wins the MRO over `AsyncPromptLibrary`'s `async def` default and left an
  asynchronous library that reused the mixin raising `TypeError` on
  `await library.reload()`.

- **The versioning layer persists, and reads back what it writes
  (breaking).** `VersionManager`, `ABTestManager`, `MetricsCollector` and
  `VersionedPromptLibrary` took a `storage: Any` and duck-typed it for `set`,
  `append` and `delete`. They take a typed `store` instead:
  `InMemoryVersionStore` when nothing is passed, or `DatabaseVersionStore(db)`
  over any of the seven dataknobs backends. Every read goes through it.

  "Breaking" understates what the old parameter did. `set` and `append` are on
  no dataknobs backend, so against any of them every write was dropped in
  silence, while `delete` matched **by name** and fired — against ids that had
  therefore never been written. Every read came from an instance dictionary
  the writes shadowed and nothing replayed. So a version created through a
  real database was invisible to anything else holding that database,
  `delete_version` reported `True` over a database that had never held it, and
  none of these coroutines ever suspended, because a method that never reads
  has nothing to await. Two of the five entities could not have been stored
  even had the verbs existed: a user's variant assignment was a bare `str`
  under a composed key, and metric events were `append`-ed to a list under one
  key, neither of which is a record.

  What a consumer sees:

  - `storage=` is now `store=`. An object that cannot answer the protocol is a
    `TypeError` at construction, naming every method it lacks — which is what
    an object written for the old parameter gets.
  - Three protocols, one per manager — `VersionStore`, `ExperimentStore`,
    `MetricsStore` — so a store need only implement the manager it serves.
    `VersioningStore` is all three, and one object still serves all three
    managers exactly as one `storage` argument did.
  - A load returns a value rather than a handle, `InMemoryVersionStore`
    included. Mutating what a manager returned no longer changes what is
    stored: `tag_version` and friends return the updated version, and that is
    the object to read. A store that handed out live references would work in
    development and lose writes in production.
  - `VersionedPromptLibrary.get_metadata` reports `store` — the store's class
    name — where it reported `storage`.
  - `VersionManager` no longer keeps a name index. Which names exist is
    derived from the versions themselves, so there is no second record of it
    to drift.
  - Nothing on this layer owns a database. `DatabaseVersionStore` is handed
    one, so the caller closes it, and no class here grows a `close()`.
  - Recording an event is one store operation, not two. `MetricsStore` has a
    `record_event` that appends the event **and** folds it into the version's
    aggregate, because folding is a read-modify-write and doing it in the
    caller puts a suspension point between the read and the write: two
    recordings for one version racing each other lose an increment, or
    collide outright creating the first aggregate.
    `InMemoryVersionStore` awaits nothing in between;
    `DatabaseVersionStore` writes the aggregate as a compare-and-set and
    re-reads and re-folds when it loses, up to
    `DatabaseVersionStore(db, max_retries=8)` times. The fold itself is
    `PromptMetrics.fold`, so the two stores cannot come to disagree about
    what an event does to the totals.
  - `load_events(version_id, *, limit=None)` returns events **newest first**,
    and the limit reaches the query, so an unbounded stream is never fully
    materialized to answer for its most recent few. The protocol used to
    promise no order at all, which made a bound meaningless. Versions
    deliberately have no such bound: resolving `latest` and refusing a
    duplicate version string are questions about the whole set.
  - `require_store` returns the store it accepted and is exported from
    `dataknobs_llm.prompts`, so a consumer writing their own store can run
    the same check before wiring it in.
  - An aware `MetricEvent.timestamp` is stored as UTC, so the stored strings
    sort chronologically — a store asks its backend to order an event stream
    by that field, which is a comparison of the text.

- **`SyncProviderAdapter` is a `SyncBridgeAdapter` from `dataknobs-common`.**
  `bridge=`, `timeout=`, `close()`, `aclose()` and `with` all behave exactly
  as before, and it still closes the provider it wraps, which the base leaves
  to a hook because the other adopters do not own what they wrap. Two things
  are new. The bridge it accepts can be shared with anything else built on
  that base, so a service holding a sync provider and a `SyncTextEmbedder`
  need not hold two daemon threads. And it answers `async with`, which pairs
  with the `aclose()` it already had: entry initializes nothing, so an async
  holder still runs the blocking calls in a worker and takes the async form
  only for the teardown.

- **A synchronous provider carries a teardown obligation, and a wider surface
  to meet it with.** `create_llm_provider(config, is_async=False)` and
  `LLMProviderFactory(is_async=False).create(...)` return an adapter that
  allocates an event loop on a daemon thread the first time it reaches its
  provider, and holds it until `close()`. Construction itself allocates
  nothing, so building one to read `provider_name` or `get_capabilities()`
  stays free; an adapter that has served a call and is then dropped emits a
  `ResourceWarning` (which Python's default filters ignore — run under
  `-W always::ResourceWarning` to see it). `SyncProviderAdapter` is now a
  context manager, takes `timeout=` for an upper bound on a blocking wait a
  synchronous caller cannot otherwise cancel, takes `bridge=` so several
  adapters can share one thread, and offers `aclose()` for async holders, which
  frees the caller's loop for the teardown rather than blocking it. The
  provider itself is closed on the bridge in both forms: its HTTP session, its
  transports and its in-flight tasks were created by an `initialize()` that
  went through the bridge and belong to that loop.
- **tree walks bind `children` once per node rather than re-reading it.**
  `dataknobs-structures` now answers `Tree.children` with a fresh tuple rather
  than the list the node holds, so each read allocates one. `get_node_by_id`
  read it three times per path segment and the branch and RAG-metadata walks
  twice per node; each now reads once. No behaviour changed.

### Licensing

- **Relicensed from MIT to Apache-2.0.** This version and every later version
  of `dataknobs-llm` is licensed under the Apache License, Version 2.0. **All
  previously released versions remain under the MIT License**, on the terms
  under which they were published — the change is not retroactive, and the MIT
  text is preserved in `LICENSES/MIT-historical.txt`. Distributions now ship
  `LICENSE` and `NOTICE`, the package metadata declares
  `License-Expression: Apache-2.0`, and every shipped source file carries an
  SPDX `Apache-2.0` header. Building the package now requires
  `hatchling>=1.27`, which is where that metadata became expressible.

### Security

- Bumped minimum `aiohttp` requirement in the `ollama` and `huggingface` extras from
  `>=3.14.3` to `>=3.14.4` to exclude versions affected by eight advisories
  fixed in 3.14.4 (highest CVSS 8.7: GHSA-2g87-pp6c-29x5). Five are in the
  server: GHSA-2g87-pp6c-29x5 (unbounded memory or CPU use on crafted
  requests), GHSA-5wr8-gcqf-gqf3 / CVE-2026-111064 (no timeout before the
  first request bytes arrive), GHSA-9xw5-w5jj-pvcg / CVE-2026-111066
  (file-descriptor exhaustion through multipart `Request.post()`),
  GHSA-f9xw-jh8m-3mwq / CVE-2026-111748 (absolute-form request targets spoof
  `Request.scheme`) and GHSA-pqxq-w44r-73xw / CVE-2026-111750 (request
  smuggling in the pure-Python parser). Three are in client cookie handling:
  GHSA-494j-54xm-rwp3 / CVE-2026-111063 (`Secure` not enforced for a shared
  cookie), GHSA-6cjc-53gc-5rqm / CVE-2026-111065 (a `Max-Age` overflow skips
  closing a connection) and GHSA-gx76-c99x-2c96 / CVE-2026-111749 (a subdomain
  can strip a cookie's host-only scope).

  None is reachable from this package: it runs no `aiohttp.web` server, uses
  no cookie jar and passes no `cookies=`, and runs the default C parser. The
  extra still ships the dependency to consumers, so the floor moves. Surfaced
  by the floor-resolve audit (`bin/audit-floor.sh`).

- Bumped minimum `transformers` requirement in the `embeddings` extra from
  `>=5.5.0` to `>=5.25.0` to exclude versions affected by two advisories:

    - GHSA-p9cj-vqc4-6qf6 / CVE-2026-145808 (CVSS 8.7), fixed in 5.25.0. The
      `transformers serve` command does not enforce its `force_model` pin in
      the `/load_model` and `/v1/audio/transcriptions` handlers, so an
      unauthenticated client can load arbitrary models, exhausting memory and,
      with `trust_remote_code` enabled, running code from a repository it
      chooses.
    - GHSA-xrqw-3rrv-vx5w / CVE-2026-9856 (CVSS 7.1), fixed in 5.10.0. An
      arbitrary file write via path traversal in
      `PreTrainedTokenizerBase.save_pretrained()` and
      `ProcessorMixin.save_pretrained()`: keys from the `chat_template` dict
      are used directly as filenames, so a malicious Hub repository's
      `tokenizer_config.json` can escape the save directory.

  Neither is reachable from this package, which never imports `transformers`
  or runs its server, but the `embeddings` extra ships the dependency to
  consumers who may, so the floor moves rather than the findings being
  accepted. `transformers` 5.25.0 requires `huggingface-hub>=2.4.0,<3.0`, so
  an environment that pins `huggingface-hub` 1.x cannot install the extra.
  Surfaced by the floor-resolve audit (`bin/audit-floor.sh`).

- Bumped minimum `openai` requirement in the `openai` extra from `>=1.0.0` to
  `>=1.3.8`. No advisory affects `openai` itself; the floor moves because
  `1.0.0`–`1.3.7` declare `anyio<4`, and that cap is what made a fresh
  consumer install vulnerable. It pins `anyio` to `3.7.1` — the last 3.x
  release — and, because `httpx2>=2.7.0` requires `anyio>=4.10`, it drags
  `httpx2` down to `2.6.0`, which exact-pins `httpcore2==2.6.0`. `1.3.8`
  relaxes the cap to `anyio<5`, so the floor resolve sweeps eight advisories
  across those three transitives at once:

    - `anyio` (both fixed in 4.14.2): GHSA-82r6-8w77-94w6 / CVE-2026-63374
      (CVSS 9.3) — `TLSStream` encodes host names as IDNA 2003, so a
      certificate issued for the IDNA 2003 form of an internationalized
      domain validates against the IDNA 2008 name the caller asked for; and
      GHSA-5p39-cfhj-2xmp / CVE-2026-64847 (CVSS 6.8) — process-pool workers
      never drain the worker `stderr` pipe and deadlock once it fills.
    - `httpx2` / `httpcore2`: GHSA-7mj9-2mp8-4m2p / CVE-2026-84381 (CVSS 8.1,
      `wss://` through a SOCKS5 proxy skips the TLS upgrade and sends the
      handshake and every frame in plaintext; fixed in `httpcore2` 2.10.0 and
      `httpx2` 2.10.0), GHSA-8xx6-hgc6-gc2m / CVE-2026-84382 (CVSS 7.5,
      streaming decompression inflates each 64 KiB read in one allocation at
      up to 1032:1; fixed in 2.12.0), GHSA-f2fp-rgf2-35cp / CVE-2026-84378
      (CVSS 5.9, quadratic SSE line buffering; fixed in 2.10.0),
      GHSA-pf96-p4fj-6566 / CVE-2026-84380 (CVSS 5.6, a default
      `Content-Length` is emitted alongside a caller-supplied
      `Transfer-Encoding`; fixed in 2.11.0) and GHSA-h4x7-gw46-3wm6 /
      CVE-2026-84379 (CVSS 5.3, CR/LF in a `files=` per-part `Content-Type`
      injects multipart part headers; fixed in 2.11.0).

  Of the eight, only the `anyio` IDNA finding has a live path from this
  package — `httpx`'s `AsyncClient` reaches `anyio`'s `TLSStream` through
  `httpcore`'s anyio backend — and exploiting it additionally requires an
  already-redirected connection and a non-ASCII host name. `anyio.to_process`
  and `httpx2` have no call sites in this workspace. The floor moves anyway,
  because the extra ships the whole chain to consumers. Surfaced by the floor
  resolve step in the `dependency-update` workflow.

## v0.10.0 - 2026-09-03

### Fixed

- **A conversation flow never ran a single state.**
  `ConversationManager.execute_flow()` and `ConversationFlowAdapter.execute()`
  have never completed a transition in any release, for any flow: the adapter
  emitted a `functions` key that `FSMConfig` does not define (silently dropped
  before the schema became strict, a `ValidationError` after), and then called
  `process_async` on the *synchronous* FSM facade — a method removed from that
  facade before the adapter was written. Behind those sat further failures,
  each reachable only once the one in front of it was removed. The adapter now
  registers its transform and condition callables as `custom_functions` and
  drives the **async** facade, so a flow runs, yields a node per state, and
  reports what happened.

- **The adapter blocked the event loop for the whole run.** It drove
  `SimpleFSM`, whose sync bridge blocks the calling thread from inside an
  `async def`, so one flow froze every other task sharing that loop. It now
  drives `AsyncSimpleFSM` and closes it on the way out.

- **The state transform and the arc condition mis-read the engine's context.**
  Both were typed `Dict[str, Any]` and splatted the argument as a mapping, but
  the engine passes a `FunctionContext` dataclass — `TypeError` in both, one
  discarded by the engine's failed-state bookkeeping and one by the adapter's
  own handler. Both now take the engine context as what it is and read the
  conversation context from the adapter's execution state.

- **The state transform called a prompt-builder method that does not exist.**
  It asked `AsyncPromptBuilder` for `build_prompt`, and the resulting
  `AttributeError` was caught and turned into a response reading
  `[Error in state <name>]` — an error message delivered to the conversation as
  assistant content. It now calls `render_user_prompt`, and a render failure
  propagates: the run is reported as failed rather than narrated.

- **A failed flow returned the input data and reported nothing.**
  `execute()` read the FSM result's `data` without consulting its `success`
  flag, so a failed run was reported as a completed one; a raised exception was
  caught and answered with the caller's own input plus two private keys no
  caller has ever read. It now raises `OperationError`, which
  `execute_flow` surfaces as the `ValueError` its docstring already promised.
  A tripped loop guard reports its own reason (`stop_reason`, also on
  `get_execution_summary()`) rather than the engine's "no valid transitions".

- **A condition that *failed* was read as a condition that said "no".** A
  blanket `except Exception: return False` de-selected the arc, converting an
  outage in whatever the condition consults into a data-quality outcome —
  precisely the distinction the FSM engine draws deliberately one frame away.
  Evaluation errors now propagate.

- **`ConversationFlowAdapter(llm=...)` was accepted and never used.** The
  provider was stored and never read, so `LLMClassifierCondition` could not
  find one through the adapter and raised unless given its own `llm_config`.
  It is now seeded into the flow context as `_llm_provider`, which is the key
  that condition reads.

- **The adapter's internal markers no longer reach prompt templates.** The
  whole flow context was splatted into every render's parameters, so the
  seeded `_llm_provider` — a live provider object, which can hold a
  credential — was in scope for the template, and a nested prompt reference
  propagates the parent render's variables into the child's. `_llm_provider`,
  `_force_end` and `_error` are now withheld from prompt parameters; the
  provider remains where the condition reads it.

- **`get_execution_summary()["current_state"]` always named the first state.**
  It was written once at construction and never advanced. The transform now
  advances it, so the summary names the state the flow ended in.

- **`execute_flow()` could not build a single node.** It constructed
  `ConversationNode` with `role=` and `content=` parameters it does not accept
  (the node holds an `LLMMessage`), so the first yield raised `TypeError`.
  Nodes now carry a proper message and the state's prompt name.

- **An FSM tool whose callable was an *object* was never run, and the record
  claimed it had been.** `FunctionCaller.transform()` dispatched on
  `asyncio.iscoroutinefunction`, which answers `False` for a callable object
  with an `async def __call__` — the shape any stateful tool takes. Such a
  tool took the sync branch, where calling it merely *constructs* a coroutine,
  so `function_result` held an un-awaited coroutine while `function_called`
  reported the call as having happened. Nothing raised. Dispatch now judges
  what calling the function produces, which additionally awaits a plain `def`
  that returns a coroutine.

- **A synchronous FSM tool ran on the event loop.** The same sync branch
  called the consumer's function inline inside an `async def`, so a tool doing
  I/O stalled every other task sharing that loop. Synchronous tools now run on
  a worker thread, matching the sibling dispatch in `execution/parallel.py`.

- **`LLMCaller` and `EmbeddingGenerator` accepted a resource they cannot
  use.** Both guarded on `LLMResource` — the *synchronous* base — and then
  used the async API that only `AsyncLLMResource` provides. The base has no
  `generate()` at all, and its `embed()` is synchronous, so a base resource
  produced `TransformError: LLM call failed (AttributeError)` or an awaited
  `list`. Both now require an `AsyncLLMResource` and say so by name, and a
  genuinely missing resource still reports "not found". **This is
  behaviour-visible:** passing a plain `LLMResource` previously failed
  obscurely partway through the call and now fails immediately with a message
  naming the requirement.

- **`LLMCaller` reported no token usage instead of a broken contract.**
  `generate()` returns a dict for a non-streaming call and an async iterator
  for a streaming one; the non-streaming path read `usage` off the response
  without saying which it required, so a resource returning anything else
  yielded `tokens_used: None` and no error. It now names what came back and
  what was required. The blanket handler around the provider call --- which
  reports only the exception's type, so a provider's endpoint URLs and
  response bodies cannot reach a caller --- has been narrowed to the call
  itself, so this contract error keeps its own message rather than being
  re-reported as `LLM call failed (TransformError)`. That disclosure bound is
  otherwise unchanged and still covered by its recurrence guard.

- **`PromptBuilder` nested variables never worked.** A dotted entry in
  `variables` (e.g. `"user.name"`) was resolved out of the data and stored
  under the dotted key, then passed to `str.format(**variables)` — which reads
  `{user.name}` as "key `user`, attribute `name`" and so raised
  `TransformError: Missing variable for prompt: 'user'` for every such
  template. The whole nested-access branch was unreachable in effect. Dotted
  names are now resolved as a path of keys, as the code always intended.

- **A `DeterministicTask` whose `fn` was a callable *object* with an
  `async def __call__` was reported as a successful task whose value was an
  un-awaited coroutine.** `ParallelLLMExecutor` branched on
  `asyncio.iscoroutinefunction`, which answers `False` for a callable object —
  the shape anything stateful is written in, and the shape two dataknobs
  Protocols publish — so such a task took the sync branch, ran on a worker
  thread where calling it merely *constructs* a coroutine, and returned that
  coroutine inside a `TaskResult` with `success=True`. Nothing raised and the
  callable's body never ran. Dispatch now judges what calling `fn` produces
  rather than what the callable looks like, which additionally awaits a plain
  `def` that returns a coroutine — a shape no inspection of the callable can
  detect. `DeterministicTask.fn` was always documented as "may be sync or
  async"; it now behaves that way for callable objects. A genuinely
  synchronous callable still runs off the event loop, and the documented
  timeout caveat for sync tasks is unchanged.

- **`import dataknobs_llm.conversations` failed on any install without
  `dataknobs-fsm`, putting `ConversationManager` out of reach.** The FSM engine
  backs exactly two surfaces — the `fsm_integration` subpackage and
  `ConversationFlowAdapter` — but `conversations/flow/__init__.py` re-exported
  the adapter eagerly, and `conversations/manager.py` imports the FSM-free leaf
  `conversations.flow.flow`. Importing a submodule runs its parent package's
  `__init__` first, so that eager re-export pulled `dataknobs_fsm` into the
  import of `conversations`, and from there into `ConversationManager` — the
  package's headline surface — on every base install. The adapter and
  `FlowExecutionState` now resolve on first attribute access (PEP 562);
  both remain importable from `dataknobs_llm.conversations.flow` exactly as
  before, and nothing that already had the engine changes behaviour.

- **Ollama tool-call arguments could reach a consumer as a string.**
  `OllamaAdapter.adapt_response` read `message.tool_calls[].function.arguments`
  straight into `ToolCall.parameters` — declared `Dict[str, Any]`, enforced
  nowhere — with no shape check, so a model emitting JSON-encoded arguments
  produced a tool call that raised `TypeError: dict() argument after ** must be
  a mapping, not str` where consumers splat it, a long way from the parse.
  Ollama was the only adapter without a guard. The shape is now settled once,
  on the shared adapter base: `LLMAdapter.tool_call_parameters()` passes a
  mapping through, decodes a JSON string, treats absent arguments as `{}`, and
  raises `ValidationError` on arguments that are present but do not decode to
  an object — reporting the unusable tool call where it is parsed rather than
  substituting `{}` and executing the tool with no arguments at all.

- **The buffered OpenAI path dropped every tool call.**
  `OpenAIAdapter.adapt_response` built its `LLMResponse` without a `tool_calls`
  argument at all, so `OpenAIProvider.complete(tools=[...])` always returned
  `tool_calls=None` while the provider advertised
  `ModelCapability.FUNCTION_CALLING` for the model family. Only the streaming
  path surfaced calls. Two base-class hooks read `response.tool_calls` and were
  silently disarmed on that path as a result: `_analyze_response` labelled a
  tool-call-only turn `thinking_only` (empty content, tokens spent, no visible
  calls), and `_warn_if_truncated` logged the dangerous truncated-mid-tool-call
  case at `info` as though it were plain truncated prose. All three now behave
  as they always did for Anthropic, Bedrock and Ollama.

- **A `ToolCall` read back from storage did not carry the shape its type
  declares.** `ToolCall.from_dict` built `parameters` from the stored value
  verbatim, so the one guarantee `parameters: Dict[str, Any]` makes held for
  calls a provider had just parsed and not for calls read back from a
  conversation store or a capture — and consumers splat it either way. A record
  written before the adapters enforced the shape reloaded as a `str` and raised
  `TypeError` at the splat site, a long way from the load. Loading now applies
  the same normalization as a live parse, which *repairs* the realistic stored
  form rather than merely tolerating it: `to_dict` writes `parameters`
  verbatim, so the population that can exist is JSON-encoded arguments, and
  those decode.

  **Migration.** A stored call whose arguments are present but do not decode to
  a JSON object now raises `ValidationError` at the load instead of failing
  later, and `ConversationNode.from_dict` names the offending node in the
  message and in `context["node_id"]` so the record can be found and repaired.
  The loader builds every node before it builds the tree, so one such node
  fails the whole conversation load; a caller that needs the record exactly as
  written already has it, in the dictionary it passed in. No option to skip
  normalization is offered, because a `ToolCall` that keeps an unreadable value
  would leave the declared type untrue and move the failure back to the splat
  site.

  `ToolCall.__post_init__` applies the same normalization, so the invariant is
  a property of the type rather than of the door an instance came through. A
  call a consumer assembles itself reaches no adapter and no loader, and that
  was the route that could still carry an encoded string into
  `OpenAIAdapter.adapt_messages` -- which encodes unconditionally, so the
  model was handed JSON *of* JSON where the tool declares an object, with
  nothing raised anywhere on the path. With the invariant true of every
  instance however it was built, `adapt_messages` no longer needs its
  already-encoded-string branch, and the `# type: ignore[unreachable]` that
  branch carried is gone with it.

- **Unreadable tool-call arguments were answered three different ways.** A
  `ToolCall` is built at six sites across four providers, and each had settled
  the question locally: Anthropic and Bedrock substituted `{}` for arguments
  that were not a mapping, which executes the tool with no arguments at all and
  is indistinguishable from a tool that takes none; the OpenAI and Bedrock
  streaming accumulators called `json.loads` unguarded, so malformed arguments
  raised `json.JSONDecodeError` through the provider abstraction instead of the
  `ValidationError` every other parse failure in this package raises. All six
  sites now build their calls through `LLMAdapter.build_tool_calls()`, which
  normalizes each call's arguments through `tool_call_parameters()` and returns
  `None` rather than `[]` for a turn with no calls. An empty vendor call id
  becomes `None`, which it already did on two of the six paths.

- **Cost tracking has never recorded a cost.** `Tree.children` is `None` at a
  leaf rather than an empty list, and `ConversationManager.get_total_cost()`
  iterated it directly — so the walk raised `TypeError` on the first leaf it
  reached, which is every branch. `complete()` calls that walk inside a
  `try/except Exception` that logs and continues, so each completion recorded
  `Failed to calculate cost: 'NoneType' object is not iterable` and stored
  neither `cost_usd` nor `cumulative_cost_usd` on the assistant node, while
  reporting success. `get_cost_by_branch()` had the same gap on a node id that
  runs deeper than the tree. Both walks now stop at the bottom, and a
  completion stores the cost it calculated.

- **A turn whose state disappeared reported an attribute, not a reason.**
  `stream_complete()` yields to its consumer between validating the state and
  finalizing the turn, so a `reset()` in between left finalization reaching
  through `None` for a tree node — `AttributeError: 'NoneType' object has no
  attribute 'get_current_node'`, after handing that same `None` to every
  post-response middleware, which declares a `ConversationState`. The turn
  helpers now ask for the state they require and report its absence with the
  reason `complete()` has always given.

### Added

- **`rag_config_from_dict()`**, exported from `dataknobs_llm.prompts`. RAG
  settings arrive as plain mappings — from YAML, from a bot's configuration,
  from a keyword argument — and `RAGConfig` is a `total=False` `TypedDict`, so
  the known keys have to be picked out. The prompt libraries already did this
  privately; the function is now the one place the recognized key set is
  stated, and `ConversationManager.add_message(rag_configs=...)` parses through
  it instead of forwarding whatever it was handed.

- **`fsm` extra.** `dataknobs-fsm` backs `dataknobs_llm.fsm_integration`
  (`LLMResource`, `AsyncLLMResource`, `LLMSession`, `LLMProvider`, the FSM
  function library) and `ConversationFlowAdapter`. It was previously declared
  nowhere — not in `dependencies`, not in any extra, not in `all` — so
  `pip install dataknobs-llm[all]` followed by
  `from dataknobs_llm.fsm_integration import LLMResource` raised
  `ModuleNotFoundError`, and no extra existed that a consumer could have
  installed instead. Install `dataknobs-llm[fsm]`, which `[all]` now includes.
  The floor is `>=0.5.0`: that release made an undeclared configuration key fail
  the load, which is the behavior the adapter's `custom_functions` registration
  is written against.

- **`mock_tool_arguments()`** (`dataknobs_llm.testing`) derives stand-in
  arguments from a tool's JSON schema, so a test scripting a tool call does not
  transcribe them by hand:
  `tool_call_response(tool.name, mock_tool_arguments(tool.schema))`. Values are
  derived from a seed and the property's path, so a given schema and seed
  always produce the same arguments; `enum` members, nested `properties` and
  array `items` are honoured, and `required_only=True` emits only the required
  properties. It replaces — and generalizes past `EchoProvider` — the schema
  synthesis that the removed `function_call()` carried (see Removed).

- **`dataknobs-structures` is now declared.** `Tree` backs `ConversationState`
  and is imported at module scope by `conversations/manager.py` and
  `conversations/storage.py`, so every subpackage — including a bare
  `import dataknobs_llm` — requires it. It was reaching installs only through
  `dataknobs-utils`' own dependency list, which is not a guarantee this
  package's metadata made.

### Removed

- **The deprecated `function_call()` provider API.** Removed from
  `AsyncLLMProvider` and `SyncLLMProvider`, from all six provider
  implementations, from `SyncProviderAdapter`, `CachingEmbedProvider` and
  `CapturingProvider`, together with the `adapt_raw_functions()` adapter
  helpers and the `_attach_legacy_function_call()` base shim that existed only
  to serve it. Deprecated since v0.4.0 in favour of `complete(tools=...)`,
  which every provider supports and which returns the model's requests on
  `LLMResponse.tool_calls`.

  It was not merely redundant. Ollama's override re-implemented response
  parsing inline rather than delegating to its own adapter, and on a
  two-tool-call turn returned `tool_calls=None`, discarded every call after
  the first, reported `truncated=False` on a `done_reason: "length"` payload
  and carried an empty `metadata` — all four of which `adapt_response()`, 900
  lines above it in the same file, already got right. Migration: pass `Tool`
  objects to `complete(tools=[...])` and read `response.tool_calls`, a list of
  `ToolCall` with `.name` and `.parameters`.

- **`LLMResponse.function_call`.** The legacy single-call field that
  `function_call()` populated. `LLMResponse.tool_calls` carries every tool call
  the model requested, is populated by every provider, and is the only shape
  consumers need. `LLMMessage.function_call` is a different field — the
  assistant-message wire format — and is unaffected, as is the
  `LLMConfig.function_call` request parameter.

- **`EchoProvider`'s schema-derived mock arguments.** Its `function_call()`
  override generated a deterministic value per declared property from the
  function's JSON schema, which nothing on the `complete(tools=...)` path ever
  offered. The capability is back as `mock_tool_arguments()` (see Added),
  where it is a pure function of the schema rather than provider behaviour, so
  any provider double — or a consumer's own test — can use it.

- **Prompt-based tool-calling fallback.** Ollama and Anthropic answered a
  "model does not support native tools" 400 by re-issuing the request with a
  system prompt describing the functions and parsing a tool call out of the
  reply. It lived only on the removed method, so it was never available to
  `complete(tools=...)` on any provider.

### Changed

- **`EchoProvider.set_responses()` accepts any sequence.** The parameter was
  `List[str | LLMResponse | ErrorResponse]`, and `list` is invariant, so
  passing a `list[str]` or a `list[LLMResponse]` was a type error at every
  call site even though the method only copies what it is given.

### Documentation

- **The conversation-flow documentation describes the shipped API.** Seven
  published pages taught a `FlowState(prompt=..., transitions={name: Condition},
  next_states={...})` shape, a `ConversationManager.create(flow=...)` parameter
  and an `execute_flow()` returning a response — none of which has ever
  existed. They now document what the code does: `prompt_name`, the paired
  `transitions` / `transition_conditions` dictionaries, `execute_flow(flow)` as
  an async iterator of nodes, the real constructor signature of every condition
  type, arc evaluation in declaration order, the loop guards and the failure
  semantics. Every code block on the two example pages is executed as written
  before publication.

  It also states the thing the old pages inverted: **a flow state renders its
  prompt rather than calling the LLM**, and a condition therefore tests the
  text a state produced, not user input. `LLMClassifierCondition` is the only
  condition that reaches a provider.

  `ConversationManager.execute_flow()`'s own docstring is corrected the same
  way — its example raised `ValueError` on construction, and its summary
  described a run streaming as it progressed when the whole flow completes
  before the first node is yielded.

## v0.9.0 - 2026-09-02

### Fixed

- **Registering a `ModelMetadataSource` *class* in `model_metadata_sources`
  raised instead of registering it.** The registry gates class factories on
  `ModelMetadataSource`, whose `name` is a property, and `issubclass` refuses a
  Protocol carrying any non-method member — so the gate raised
  `TypeError: Protocols with non-method members don't support issubclass()`
  before judging anything, naming neither the registry, the protocol, nor the
  class. This is the registry's own documented extension point: an in-house
  gateway or proxy registering a source without a dataknobs release met it on
  the obvious shape, a class implementing the published protocol. Only the
  callable-factory route worked, and it is the only one this package's tests
  had exercised.

  Fixed in `dataknobs-common`'s `PluginRegistry` — see its changelog. A source
  class now registers and resolves; one missing a protocol member is still
  refused, with a message naming the member.

- **The FSM `LLMResource` no longer invents an embedding it could not
  compute.** Its sync `embed()` routed to one of three per-provider methods
  and answered everything else with `[[0.1] * 768]` — a constant vector of a
  plausible width. A wrong width is caught by a vector store on write; a
  constant vector of the *right* width is accepted, indexed, and returned as a
  nearest neighbour to every query, and no component downstream is positioned
  to notice. `LLMResource("r", provider="anthropic", ...).embed(["x"])`
  returned 768 floats of 0.1 for a provider whose own `embed` raises, and
  `provider="echo"` — a working provider the FSM-side enum has no member for —
  got the same treatment.

  The OpenAI branch did not reach that fallback because it could not reach
  anything: its first line was `from dataknobs_fsm.llm.base import LLMConfig`,
  above the `try`, naming a module that stopped existing when LLM
  functionality was consolidated into this package. Every OpenAI embedding
  call through this class raised `ModuleNotFoundError`. The sibling
  `_openai_complete` imported the moved path correctly, so the migration
  missed exactly one line — and nothing noticed for as long as nothing called
  it, which is the same reason all of the above survived: every test of this
  class exercised `AsyncLLMResource`, which overrides `embed`.

  `complete()` had the milder form of the same defect. The OpenAI and
  Anthropic paths ended `except Exception as e: return {"choices": [{"text":
  f"Error: {e!s}"}]}`, putting the failure in the field every caller reads as
  the model's own words. Neither logged.

  Both operations now delegate to the provider layer, and a provider that
  cannot serve a request says so: failures raise `ResourceError` naming the
  resource and the operation, with the provider's own exception on
  `__cause__` — including the `NotImplementedError` from a provider with no
  embeddings API. **This is a behaviour change for any caller that read a
  failure out of the returned dict**; there is no longer a returned dict to
  read it from.

- **The `LLMResource` credentials and endpoint are the configured ones.** The
  OpenAI and Anthropic paths built their own config from `kwargs` and then the
  environment, so a resource constructed with an explicit `api_key` reported
  `Error: OpenAI API key not provided`, and neither path passed `api_base` at
  all — a resource pointed at a compatible gateway called the vendor's default
  host instead. One `_provider_config()` now builds the config for every
  operation from the resource itself, `dimensions` included, so the embedding
  width rule reaches this class too.

- **`LLMResource` builds its provider once instead of per call.** Seven
  per-provider methods — three for embeddings, four for completions —
  reimplemented what `create_llm_provider` already does: `urllib.request`
  with no timeout on both Ollama paths, and a `from_pretrained` pair or a
  fresh `pipeline` on every HuggingFace call. They are gone, and the class
  now holds its providers across calls as `AsyncLLMResource` always has,
  closing them in `close()`. `embed_model=` still selects an embedding model
  per call, and gets a provider of its own to do it: `config_overrides` is a
  completion-only parameter, so a model passed to `embed()` would have been
  honoured in the signature and dropped in fact.

- **A stated embedding width is honoured or refused, never ignored.**
  `LLMConfig.dimensions` was documented as the embedding dimensionality on
  `LLMConfig` itself, described by `create_embedding_provider` as forwarded to
  the provider, and offered again as a per-call `dimensions=` keyword in
  `AsyncLLMProvider.embed`'s own docstring. One provider read it — Bedrock's
  Titan path. `EchoProvider` read a different key (`options["embedding_dim"]`),
  and OpenAI, Ollama and HuggingFace read neither. The keyword was accepted
  and discarded by all five. (Anthropic is not among them: it has no embedding
  endpoint at all, and its `embed` raises.)

  So a config asking `text-embedding-3-large` for 512-dimensional vectors
  received 3072: valid vectors, six times wider than requested, at six times
  the storage and the price. Nothing raised at any layer. The first component
  to object was a vector store rejecting the write, and that message names the
  store rather than the misconfiguration — which is how a reader ends up in
  the wrong file.

  There is now one rule, resolved once on the base and wired into each
  provider's `embed`:

  - **The call beats the config.** `LLMProvider._requested_embedding_dimensions`
    reads the per-call `dimensions=` keyword, else `LLMConfig.dimensions`. No
    provider decides precedence for itself; that is how three different
    readings of one field accumulated.
  - **A model that accepts a width gets one — and only such a model.**
    `LLMProvider._forwardable_embedding_dimensions` returns the requested width
    only when the model advertises `EMBEDDING_DIMENSIONS`, so both forwarding
    providers apply one gate rather than each writing its own. OpenAI forwards
    `dimensions` to `embeddings.create` for `text-embedding-3-*`; Bedrock's
    Titan body takes it (and now takes the per-call keyword, which reading
    `config` directly had made unreachable). A width stated for a model that
    cannot take one never reaches the wire, so the refusal is ours, naming the
    model, rather than the vendor's own validation error.
  - **A model whose width is fixed is checked, not ignored.** Ollama's
    `/api/embeddings` and HuggingFace's feature-extraction endpoint have no
    width parameter, and `text-embedding-ada-002` rejects one.
    `LLMProvider._check_embedding_width` raises `ValueError` naming the model,
    the width asked for and the width returned. Declaring the width a model
    *does* produce stays valid and silent — the rule is that a stated width is
    never ignored, not that one may not be stated. Nothing is sent when
    nothing is stated, so ada-002 keeps working.

  **`ModelCapability.EMBEDDING_DIMENSIONS` answers which of the two applies,
  before anything is embedded.** That is the point rather than a convenience:
  a vector column is created at a fixed width before the first vector exists,
  so the consumer choosing that width cannot afford to learn the answer by
  making a call. It resolves from the bundled model tables — declared for
  `text-embedding-3-small` / `-3-large` and `amazon.titan-embed-text-v2`, and
  pointedly absent for `text-embedding-ada-002` and for the `amazon.titan-embed`
  family alias — Titan V1's width is fixed at 1536, and the alias is what an
  unrecognised member of that family resolves to, so a `yes` there would be read
  as "selectable" before any call is made — and is overridable through
  `model_profile_overrides`, so a model released after the table was written
  needs no release here.

  **Behaviour change: `EchoProvider` now sizes its vectors from
  `config.dimensions`** when set, falling back to `options["embedding_dim"]`
  and then to 768. A config setting both gets `dimensions`. Configs using only
  the legacy option are unaffected. This matters past Echo itself: a testing
  provider whose vectors ignore the width its config states makes every test
  written against that config a demonstration of the defect rather than a
  guard against it.

- **`CAPABILITY_ORDER` silently dropped any `ModelCapability` missing from it.**
  `ProfileDetectionMixin._detect_capabilities` projects the resolved capability
  set through that tuple, so a member not listed is not merely unordered — it
  is dropped from every provider that resolves through a profile, while the
  bundled resource and every source still report it, and nothing raises. Found
  by adding `EMBEDDING_DIMENSIONS`: two model tables declared it, both OpenAI
  sources returned it, and `get_capabilities()` answered `['embeddings']`.
  `test_capability_order_covers_the_enum` now fails when the tuple and the enum
  fall out of step.

- **The embedding cache served a vector of the wrong width on a hit.**
  `CachingEmbedProvider` was built on "same (model, text) always produces the
  same vector", which the width rule above falsifies: for a model whose width
  is selectable, `(model, text)` no longer determines the vector — `(model,
  text, width)` does. A hit returns without consulting the inner provider and
  therefore without the width check on the way out, so embedding a text at 512
  and then asking for it at 256 returned the 512-wide vector, silently. A mixed
  batch was worse: one text hit at the old width while its neighbour missed and
  was embedded at the new one, returning a list whose members disagreed with
  each other.

  The cached identity is now the model qualified by the requested width, so a
  differing width is a different row, and an unstated width is its own identity
  rather than a wildcard. Qualifying at the call site rather than adding a
  parameter to `EmbeddingCache` leaves every out-of-tree cache implementation
  working unchanged, and makes a persisted row self-describing. Two identical
  requests are still one inner call. The width check also runs on the way out
  of the wrapper, which covers a cache implementation that ignores the identity
  it was handed.

  Rows written by an earlier version are keyed on the bare model name and are
  no longer read. That is a one-time miss, not a loss: their width was never
  recorded, so there was no way to tell which requests they could answer.

- **`AsyncLLMProvider.stream_complete` is declared as what it returns.** It was
  `async def ... -> AsyncIterator[LLMStreamResponse]` with a `pass` body, which
  types the call as a *coroutine wrapping* an iterator. Every one of the seven
  providers implements it as an async generator, so the call really returns the
  iterator, and `async for` over it — what every call site in this repo does,
  and what this package's own examples show — is correct.

  Nothing broke, because nobody believed the declaration. What it cost was
  advice: a type checker reported each of those correct call sites as *"not
  async iterable ... Maybe you forgot to use `await`?"*, and taking that
  advice raises `TypeError` at runtime. It reported six of the seven
  providers, plus the capturing provider in `testing`, as incompatible
  overrides of their own base for good measure. Consumers type-checking
  against this package saw the same on their own call sites. The declaration
  is now `def ... -> AsyncIterator[...]`, matching
  `SyncProviderAdapter.stream_complete`, which has always been spelled that
  way. Thirteen findings across twelve files went with it, and runtime
  behaviour is unchanged.

- **`VectorRetriever.index_documents` and `.retrieve` run.** Both opened with
  `from dataknobs_fsm.llm.providers import get_provider`, a module the FSM →
  LLM migration removed, so both raised `ModuleNotFoundError` on their first
  line — and `LLMWorkflow._execute_rag` calls `retrieve`, so the whole RAG
  workflow went with them. Behind that import was a branch on
  `config.provider_config`, a field `RAGConfig` has never declared, whose
  `else` was the embedding path that actually works. The fallback was
  unreachable behind a guard that could not itself be evaluated.

  The unreachable branch is gone and the content-derived embeddings it fell
  back to are now the path. They are deterministic and stable but carry no
  semantic structure, so this ranks consistently rather than meaningfully;
  `RAGConfig.embedding_model` names a model nothing consults. For real
  embeddings use `create_embedding_provider` / `LLMProviderEmbedder` with a
  vector store from `dataknobs-data`. Both the retriever's methods and the
  inert field are now covered.

- **`LLMWorkflow` builds an FSM again, and its end state is terminal.** Every
  state `_build_fsm` assembled carried a `type` key — `initial`, `task`,
  `terminal` — that the FSM state schema has never declared. While unknown keys
  were discarded in silence the workflows built, but `{"name": "end", "type":
  "terminal"}` produced an ordinary state, so **no workflow type here had a
  state the engine treats as final**. Now that the schema refuses a key it does
  not declare, the same dicts would have failed to load at all; the keys are
  gone and the end state is marked `is_end`. `_build_fsm` runs from
  `__init__`, so this was reached by constructing a workflow of any type.

  It was covered by nothing: the module's tests asserted that its names import,
  which stays true of a class whose constructor raises. Each workflow type is
  now built and checked for a terminal state.

- **`LLMProviderEmbedder.embed` refused a provider that answered with a 2-D
  `np.ndarray`.** The check separating "a batch of vectors" from "one flat
  vector" tested `isinstance(row, (list, tuple))`, which is false for a row of
  an ndarray — so a perfectly valid batch was accused of being "a flat vector
  for a list of N texts", a message that names the one mistake such a provider
  had not made. The preceding truthiness test never got that far: `if raw` on
  a 2-D array raises `ValueError: The truth value of an array with more than
  one element is ambiguous`.

  Latent rather than live: every provider shipped here returns plain lists.
  The shape is the natural output of a locally hosted model, and
  `AsyncLLMProvider.embed`'s return type is documented rather than enforced.
  Classification is now by whether the row has a length, which needs no numpy
  import in this package, and a genuinely flat answer still raises `TypeError`.

### Added

- **`LLMProviderEmbedder`** and **`create_text_embedder`** (`dataknobs_llm`) —
  an embedding provider presented as the `TextEmbedder` seam that
  `dataknobs-data` declares. `dataknobs-data` owns the protocol and this
  package owns the implementation, because the dependency runs that way and
  only that way: `data` cannot import `llm`. The adapter satisfies the protocol
  *structurally* rather than inheriting it, and imports it under
  `TYPE_CHECKING` alone — so the conformance is checked by the type checker
  while nothing pulls `dataknobs_data.vector`, and numpy behind it, into an
  `llm` import.

  There is no conversion in it. `AsyncLLMProvider.embed` already returns
  `list[list[float]]` for a list input, which is exactly what the protocol
  returns, and that absence is the seam's justification rather than an
  oversight. What the adapter adds is the two things a bare provider cannot
  answer in the shape a *stored* vector needs: a settled `dimensions`, and a
  stable `model_id` — `provider:model`, built from the provider's own resolved
  name so two embedders reaching the same model agree — to write beside the
  vector as its staleness key.

  `dimensions` is answered from what was declared (the constructor argument,
  else the provider's configured value) and otherwise from what was observed on
  the first `embed`. Never by probing, because a probe is a network round trip
  and this is a property callers read freely. A *declared* width is checked
  against the first batch rather than trusted: `EchoProvider` sizes its vectors
  from `options["embedding_dim"]` and ignores `config.dimensions` entirely, so a
  config asking for 16 yields 768 with nothing raised. Until something declared
  a width beside `embed`, that had nowhere to surface — downstream it is caught
  by a vector store rejecting the write, which names the store rather than the
  embedder that was actually misconfigured.

  A flat vector returned for a list input raises `TypeError` rather than being
  read as a batch of one-dimensional vectors, and an empty batch returns without
  calling the provider at all — a contract requirement, since providers
  disagree about what an empty embed request means and some error on one.

  `create_text_embedder` wraps `create_embedding_provider`, so it accepts the
  same typed `LLMConfig` or dict forms and forces `mode=embedding`. **No new
  config type**: an embedder config *is* an `LLMConfig`, so this adds a runtime
  surface and not a configuration one.

### Changed

- **`list_conversations` and `search_conversations` refuse a `sort_order` they
  cannot honour**, and take a `SortOrder` as readily as a string. Both declared
  the parameter as a bare `str` and forwarded it to the query layer, which used
  to read every spelling it did not recognise as descending — so `"descending"`,
  `"DESCENDING"` and `"newest"` all produced the intended order by accident and
  agreed with the `"desc"` default. That layer is now strict, which would have
  surfaced here as a `StorageError` raised from inside the broad `except` around
  each body: a fault in the caller's own argument, reported as a storage
  failure it can do nothing about. The order is now read at the boundary, before
  that `except`, so the caller gets the `ValueError` and a message naming the
  spellings that work. `list_conversations` reads it even when no `sort_by` is
  given, where an unusable spelling previously passed unmentioned.

- **The `WizardStateSnapshot` deprecation names its versions.** 0.8.0 announced
  the alias as resolving "for one minor version", which names neither the
  release that started the clock nor the one that stops it — a caller could not
  act on it, and nothing could check it. Both warnings and the surrounding
  prose now say the alias was deprecated in 0.8.0 and is removed at 1.0.0. The
  v0.8.0 entry below is amended to match, so a reader arriving at it later is
  not told the wrong schedule. Nothing about what the alias resolves to, or
  when it warns, changes.

## v0.8.0 - 2026-08-26

### Added

- **`ToolExecutionContext.wizard_data()` — a supported way for a tool to reach
  wizard data.** Until now the only route was
  `context.wizard_state.collected_data`, guarded by a `wizard_state` check that
  the accessors written around it consistently collapsed into an empty dict. A
  tool run outside a wizard therefore appended to a fresh throwaway, saw its own
  write, and reported success. The new accessor returns `None` in that case,
  deliberately, so the condition is one a tool can detect and report. When there
  *is* wizard state the dict comes back by reference, as before.

- **`ConversationState.live_wizard_state` — a per-turn channel a reasoning
  strategy can publish its live wizard state on.** `ToolExecutionContext.from_manager`
  prefers it over rebuilding state from persisted conversation metadata, which
  is the difference between a tool seeing this turn's values and seeing the last
  save's. It is a transient attribute alongside `turn_data`: not a dataclass
  field, absent from `to_dict()` / `from_dict()` / `asdict()`, and never
  persisted. A strategy that publishes nothing leaves it `None` and the metadata
  route runs exactly as it did before.

  The channel deliberately sits on `ConversationState` rather than inside
  `metadata`: wizard data is deep-copied on restore precisely so live state and
  persisted metadata cannot share a reference, and a live view for tools must
  not reintroduce that sharing from the other side.

  No strategy in this package publishes on it. Until one does, a wizard tool
  still reads the last save, and its writes are still overwritten when the turn
  is saved — which is the behaviour this channel exists to end, but does not end
  on its own.

### Deprecated

- **`WizardStateSnapshot` is now `ToolWizardState`.** `dataknobs_bots` exports an
  unrelated and much larger dataclass under the same name, and shipped prose
  already names a field on `WizardStateSnapshot` that only one of the two has.
  The tool-facing class is the one that moved, since it is the one whose name did
  not say what it was. `WizardStateSnapshot` remains as an alias in
  `dataknobs_llm.tools` and `dataknobs_llm.tools.context` until 1.0.0, when it
  is removed, and emits a `DeprecationWarning` when read from either. Type
  checkers still resolve it to the class, so an unmigrated call site keeps full
  type precision while it lasts.

### Fixed

- **Extra arguments to `LLMProviderFactory.create()` reach the provider.**
  The signature has taken `**kwargs` and the docstring has described
  them as "Additional arguments passed to provider constructor" since before
  the provider registry existed, and neither branch ever passed them on. A
  caller supplying `prompt_builder=` or, on `EchoProvider`, `responses=` got a
  provider built from defaults and no error saying so. Forwarded now, on both
  the async and the sync-adapter branch.

- **`create_llm_provider()` returns the one provider the call can produce.**
  It is overloaded on `is_async`, so the default gives back an
  `AsyncLLMProvider` and `is_async=False` a `SyncProviderAdapter`; a caller
  passing a runtime `bool` still gets the honest union. This is the typed
  entry point to prefer when the mode is known at the call site.
  `LLMProviderFactory.create()` keeps returning the union — `is_async` is a
  *constructor* flag there, and the method has to stay callable through the
  `Config` factory protocol, where the caller holds a factory object and not
  the flag that built it.

- **The factory's sync arm names the class it actually returns.**
  `create()` declared `AsyncLLMProvider | SyncLLMProvider`, but
  `SyncProviderAdapter` wraps an async provider rather than subclassing
  `LLMProvider`, and no `SyncLLMProvider` subclass exists in tree — so that arm
  was uninhabited, held down by a `# type: ignore[return-value]` on the return.
  The guide already described the real behaviour; only the signature disagreed.

- **The provider registry produces providers, not provider classes.** Its type
  parameter read `type[AsyncLLMProvider]`, carried across verbatim from the
  plain `dict[str, type[AsyncLLMProvider] | None]` it replaced —
  `PluginRegistry[T]`'s parameter is what a registration *produces*, and a
  provider class is already a callable that produces one. Registering a
  built-in provider was an argument-type error, and instantiating what
  `get_factory` returned yielded a class rather than a provider.

  Nothing about the registrations or lookups changes at runtime; what changes
  is that the union this leaked no longer reaches callers. Inside the package
  it had made `provider.complete(...)` statically ambiguous between a
  coroutine and an `LLMResponse` wherever a sync provider was requested,
  because the two halves of the interface differ in exactly that way.

- **Documented examples named database config keys the backends do not
  have.** `file_path` in `DataknobsConversationStorage`'s docstring, and
  `db_path` / `base_path` across six conversation-storage examples in the
  user guide and best-practices guide. The field is `path` in every case.
  Each example built a database at the config default rather than at the
  location it named — the SQLite ones at `:memory:`, so an example about
  persisting conversations to a file persisted nothing. The backend configs
  now refuse an unrecognised key instead of discarding it, which is how
  these surfaced.

## v0.7.1 - 2026-08-19

### Fixed

- **Two docstring examples that could not run.** Both reached for a vector
  capability through `database_factory` and invented a backend name for it:
  `AsyncLLMProvider.embed` closed with a "store in vector database" block
  calling `database_factory.create("vector_db")`, and the `AsyncPromptBuilder`
  module example opened with `database_factory.create("vector",
  embedding_model="...")`. Each is a `TypeError` before it is anything else —
  `create` takes `**config`, so the backend name cannot be passed positionally
  — and neither `vector_db` nor `vector` is a database backend; the `embed`
  example then passed a plain dict where `create` requires a `Record`.

  The `embed` block is gone rather than corrected. It was teaching another
  package's storage API from inside the embedding API's docstring, which is
  how it came to be wrong in three ways without anything noticing;
  `VectorStoreFactory` is named in `See Also` instead. The prompt-builder
  example keeps its database, which is load-bearing — it is what the adapter
  wraps — and now builds it correctly, from `async_database_factory`, since
  `AsyncDataknobsBackendAdapter` takes an `AsyncDatabase` and the sync factory
  was the wrong one regardless of the backend name.

## v0.7.0 - 2026-08-11

### Added

- **`LLMProvider.provider_name`** — the canonical provider *family* key
  (`"openai"`, `"anthropic"`, …), inherited by every provider including
  consumer-registered ones, and forwarded by `SyncProviderAdapter` (which
  wraps rather than subclasses, so it inherits nothing — and is the object
  the factory returns for `is_async=False`, there being no `SyncLLMProvider`
  subclasses in tree). Lower-cased, so it matches the key the
  provider registry resolved the class on regardless of how the config author
  spelled it: `provider: OpenAI` and `provider: openai` both report
  `"openai"`. This is the identifier to key rate tables, metrics labels, and
  structured log fields on. The verbatim configured string remains available
  as `provider.config.provider`.
- **`LLMProvider.impl_name`** — the concrete provider *class* serving a call
  (`"OpenAIProvider"`, `"CachingEmbedProvider"`), for diagnostics only. The
  two accessors exist because a provider answers two different questions
  about its identity: what it is billed as, and what object is in the path.
  For a wrapped provider they diverge, and keying a lookup table on the
  second is the defect the pair exists to prevent.

- **`provider_name` is assignable**, for a provider whose family the config
  cannot name — an OpenAI-compatible gateway configured as
  `provider: openai-compatible` but billed as `acme`. The assignment is
  canonicalized like a configured value, and `None` clears it. This also
  keeps a pre-existing de-facto extension point working: consumers read the
  attribute through `getattr`, so a consumer provider could already set it
  before it became a property, and a read-only property would have revoked
  that with an `AttributeError` at construction.

- **`LLMProviderFactory.list_providers()`** — every registered family key,
  sorted. The read-side counterpart to `register_provider`, and the supported
  way to answer "what can `provider:` be set to?" for config validators,
  schema generators, and interactive config builders. Reflects consumer
  registrations, so those tools no longer have to transcribe a literal that
  cannot include anything registered later.

- **`CostCalculator.cost_from_tokens(pricing, input_tokens, output_tokens)`**
  — the public entry point for callers holding **token counts** rather than
  an `LLMResponse`: usage accumulated across a multi-call turn, a stored
  usage record, an estimate. `calculate_cost` is the response-shaped
  equivalent and now delegates to it. (Promoted from a private helper; there
  was no public way to price raw token counts through the documented
  arithmetic home.)

### Changed

- **`ConversationManager` persists the canonical provider family** on
  assistant-node metadata. `metadata["provider"]` previously carried
  `config.provider` verbatim, so a deployment configured `provider: OpenAI`
  persisted `"OpenAI"` while the same turn's cost bucket and turn log
  recorded `"openai"`. Node metadata is durable, so that disagreement
  outlived the process that wrote it and split any analytics joining stored
  conversations to cost or telemetry. Consumers reading this field for a
  capitalized-config deployment will see the canonical key from now on;
  historical rows are unchanged.

### Fixed

- **A non-finite `Retry-After` header is no longer parsed into a wait.**
  `float()` accepts `"inf"`, `"Infinity"`, and `"nan"`, and the header is
  written by whatever endpoint the deployment configured — a self-hosted
  inference server, a gateway, a proxy. A non-finite value is not a duration:
  it cannot be slept on, and a caller converting it to RFC 7231 delay-seconds
  gets `OverflowError` or `ValueError`. It now yields no hint rather than one
  the next caller chokes on. (The `dataknobs-bots` API layer, which turns
  `retry_after` into a `Retry-After` header inside its error handler, was that
  next caller; it is hardened independently.)

- **The FSM integration layer no longer relays a vendor rendering.** Provider
  translation withholds it, but those transforms wrap `except Exception`
  around a live provider call and built their `TransformError` from the
  result — so an endpoint URL or a relayed response body reached an error that
  never passed through the translation path. Same for the LLM resource
  providers, whose text is an SDK client constructor's.

- `ResponseValidator` reported a schema failure by interpolating pydantic's
  whole rendering into the message — a multi-line blob carrying each field's
  `input_value` and a versioned docs URL — while leaving `validation_errors`,
  the parameter the error class has for exactly this list, empty. The message
  now says how many fields failed, `validation_errors` names them, and
  pydantic's rendering stays reachable on `__cause__`.

- Schema extraction attributed records to a munged class name rather than to
  the provider family. It read a private `_provider_name` attribute that no
  provider sets, then fell back to lower-casing the class name and stripping
  `"provider"` from it — correct for the built-in providers only by naming
  convention, and wrong for any wrapper: a `CachingEmbedProvider` wrapping an
  Ollama provider recorded `"cachingembed"`, which names no family. Records
  now carry `provider_name`, so wrapped providers are attributed to the
  family actually serving the call.

- Schema extraction recorded `model_used=None` for every extraction that did
  not pass `model=` explicitly. It read a private `_model` attribute that no
  provider sets — the same defect as the class-name munging above, one line
  away in the same expression. It now reads the provider's public
  `config.model`.

- Corrected install instructions that named extras this package does not
  declare: `dataknobs-llm[all-providers]` (the real roll-up is
  `dataknobs-llm[all]`), `dataknobs-llm[dev]` (dev dependencies live in a
  uv dependency group, not an extra — use `uv sync --all-packages` from a
  workspace checkout), and `dataknobs-llm[yaml]` for file-based prompt
  libraries (`pyyaml` is a base dependency, so no extra is needed). Each
  previously resolved to the base package with a pip warning.

### Changed

- The `ImportError` raised when aiohttp is missing now points at the
  floor-governed extras — `pip install 'dataknobs-llm[ollama]'` /
  `pip install 'dataknobs-llm[huggingface]'` — instead of an unqualified
  `pip install aiohttp`, so a consumer following the hint gets the
  CVE floor declared below rather than an unconstrained aiohttp.

### Security

- **A translated vendor error no longer carries the vendor's own rendering in
  its message.** Every provider built the message as `f"<Vendor> API error:
  {exc}"`, and two of the types translation produces —
  `dataknobs_common.exceptions.ValidationError` and `RateLimitError` — are
  rendered *with their message shown* at an HTTP boundary by the
  `dataknobs-bots` API layer, at 422 and 429. So the vendor rendering reached
  the response body: `aiohttp.ClientResponseError` renders the endpoint URL
  verbatim (on a self-hosted deployment, an internal hostname and port), the
  OpenAI and Anthropic SDKs relay the response body, and botocore names the
  AWS operation.

  The message is now written by the shared dispatcher from the provider family
  and the status — `"openai API error (HTTP 400)"`, or `"ollama API error"`
  when the transport gave no status. A context-window overflow appends
  `": request exceeds the model's context window"`, the one 400 worth telling
  apart in the text because the caller can act on it; naming it needs none of
  the vendor's words, since `ContextLengthExceededError` has already been
  chosen by then. The rendering stays on `__cause__`, which every translating
  call site already preserved.

  This is a behaviour change for anyone matching on the text of a translated
  error rather than on its type; the type mapping, `retry_after`, and
  context-window-overflow detection are all unchanged.

  `_dataknobs_error_for_status`'s second parameter is renamed `message` →
  `detail` to say what it now is: classification material — overflow detection
  reads it — that is never disclosed. A provider cannot influence the message
  at all, which is what extends the fix to a provider this package has never
  seen, rather than only to the five it ships.

  **For an out-of-tree provider, that last sentence is the breaking part.** A
  provider passing `message=` gets a `TypeError` and finds out immediately; one
  passing the same string positionally keeps type-checking and keeps
  classifying correctly, but its message is now written by the dispatcher and
  the string it passes is read and discarded. That is deliberate — a provider
  choosing its own message is precisely the hole being closed, so there is no
  opt-out — but it is silent, and no warning can distinguish a string passed as
  classification material from the same string passed as a message. Providers
  outside this package should expect their translated errors' text to change.

- Bumped minimum `aiohttp` requirement (extras: `ollama`,
  `huggingface`) from `>=3.14.1` to `>=3.14.3` to extend the prior
  `<=3.13.3` CVE sweep (highest CVSS 9.1: GHSA-63hf-3vf5-4wqf)
  through the 3.14.2 and 3.14.3 advisories flagged at the floor
  resolve. The one reachable finding is GHSA-cq5v-8q36-5273 /
  CVE-2026-69244 (CVSS 7.1, out-of-bounds heap read in the C
  response parser while building an error message for a malformed
  chunked response, causing a client-side DoS), fixed in 3.14.3:
  every `aiohttp` call site in this package is an outbound
  `ClientSession` parsing server responses, and the advisory's
  `AIOHTTP_NO_EXTENSIONS=1` workaround is not set. The floor also
  sweeps two 3.14.2 fixes triaged unreachable —
  GHSA-mfx4-hv73-q22v / CVE-2026-69243 (CVSS 6.3, HTTP request
  smuggling via WebSocket upgrade) affects the server-side
  component, which this package does not use, and
  GHSA-mq44-7p77-q5h7 / CVE-2026-59881 (CVSS 6.9, WebSocket client
  decompressing RSV1 frames without a negotiated
  `permessage-deflate` extension) has no `ws_connect` call sites to
  reach it. The inline floor comment in `pyproject.toml` records the
  same per-advisory triage so future audits surface the reasoning
  rather than re-deriving it.

## v0.6.9 - 2026-07-29

## v0.6.8 - 2026-07-27

### Added

- **`ConversationManager.reset()` — roll a conversation back to its empty
  pre-message state.** The first message *becomes* the tree's root node, so
  there is no earlier node to `switch_to_node` to when undoing all the way back
  through it. `reset()` is the "before turn 0" counterpart: it drops the message
  tree, clears `state`, and deletes the persisted copy from storage — while
  preserving the conversation's identity (its id, including an auto-generated
  one captured from live state, plus the pristine pre-turn-0 seed metadata), so
  the next `add_message` rebuilds a clean single-node tree under the same id.
  Because a materialized `state.metadata` aliases the seed bucket, per-turn
  writes made through the metadata property during the dropped turn would
  otherwise persist in the seed; `reset()` restores the seed as it stood
  entering turn 0, so transient per-turn state cannot resurrect on the rebuild.
  A cross-process `resume` in the empty gap sees a fresh (not-found) conversation
  rather than resurrecting the dropped tree. Note the whole tree is dropped — unlike `switch_to_node`,
  the rolled-back branch is not preserved; use it only at the
  conversation-start boundary, where nothing legitimately precedes the dropped
  content.
- **HuggingFace model-metadata binding (heuristic-primary, override-rich).**
  `HuggingFaceProvider` now resolves capabilities through the model-metadata
  substrate and lights up config-`model_profile_overrides` for **every** facet —
  the last provider migrated off the inline capability-substring lists. Its
  resolver is the leanest of the bindings: **config override → repo-name
  capability heuristic**, with no live source (HuggingFace has no walker-shaped
  offered-set — the per-model Hub lookup is a distinct source shape deferred to
  its own design pass) and no bundled resource / vendor pricing / output ceiling
  (its model space is unbounded and community-driven; per-repo facts come from
  the consumer override). The heuristic emits the complete capability set from the
  repo name — `TEXT_GENERATION` always; `EMBEDDINGS` for the dominant embedding
  families (`sentence-transformers/*`, `feature-extraction`, and the `minilm` /
  `bge` / `gte` / `e5` / `instructor` family markers), excluding cross-encoder
  rerankers (any embed-marker match is dropped when the repo also carries a
  `reranker` token); and `CHAT` for a `chat` / `instruct` / `conversational`
  substring (so fused names such as `chatglm3` / `openchat` keep resolving `CHAT`)
  — deliberately never `STREAMING` (HuggingFace's stream is a simulated single
  yield) or `FUNCTION_CALLING` (the Inference API rejects tools). `EMBEDDINGS` and
  `CHAT` are structurally disjoint (an embedding repo never also resolves `CHAT`,
  because embed is resolved first and suppresses the chat check — which also
  neutralizes the `instruct` ⇄ `instructor` collision without token matching). Context window, rejected params, param remaps,
  pricing, and availability are `None` from the heuristic and lit up only by
  `model_profile_overrides` (including a `pricing` override to model
  private-endpoint cost, which lights up `get_pricing` / `estimate_cost` —
  HuggingFace sources no pricing of its own). `validate_model` keeps its
  authoritative `GET {base}/{model}` liveness probe but honors an `available`
  override pin (a private-gateway / TGI consumer that wants to skip the probe),
  now via the shared `ProfileDetectionMixin.validate_model`.
- **`ConfigOverrideSource` gains an injectable `match=` matcher.** The
  config-override layer now accepts the same `match=(model, keys) -> key | None`
  argument the live source already had (default `match_family_key`,
  byte-identical for existing adopters) so a provider whose **per-repo override
  map** keys collide under pure-substring matching can inject its own rule.
  HuggingFace needs this: its repo ids share prefixes (`meta-llama/Llama-3.1-8B`
  is a substring of `meta-llama/Llama-3.1-8B-Instruct`), so the default matcher
  would resolve a request for the base repo to the `-Instruct` override —
  HuggingFace injects an exact repo-id matcher that closes the collision. A
  general consumer-extensibility seam, not a HuggingFace special case.
- **Ollama model-metadata binding (live-first, local).** `OllamaProvider` now
  resolves capabilities, context window, and availability through the
  model-metadata substrate, sourced **live-first** from the local server: a
  per-provider source walks `GET /api/tags` (installed models) and enriches each
  with `POST /api/show` (the server's authoritative `capabilities` array and
  `model_info.<arch>.context_length`), with a corrected name-based heuristic as
  the graceful-degradation fallback for older servers (or any server that reports
  no usable capability array — an empty or all-unrecognized report degrades to
  the heuristic rather than resolving the model to zero capabilities). This
  replaces the hardcoded capability-substring lists that went stale each release
  — modern families the old lists missed (`llama4`, `gpt-oss`, `qwen3`, …) are now
  tool/vision-detected from the server's own report, and `max_input_tokens` is
  populated for Ollama (the input budget was previously dead). `validate_model`
  now reads the resolved `available` facet (installed → `True`, not-installed /
  unreachable → `False`), force-refreshing the live cache first so a model pulled
  since the last request is seen immediately (an authoritative liveness check, not
  a value that can lag by up to the metadata TTL). A consumer's `LLMConfig.model_profile_overrides` wins
  per facet — including an optional `pricing` override to model private GPU cost,
  which lights up `get_pricing` / `estimate_cost` (Ollama sources no pricing of
  its own — local/free). The live cache is tunable via `options`
  (`model_metadata_live` / `model_metadata_ttl` / `model_metadata_refresh_timeout`).
- **`LiveApiSource` gains an injectable `match=` matcher.** The substrate live
  source now accepts a `match=(model, keys) -> key | None` argument (default
  `match_family_key`, byte-identical for existing adopters) so a vendor whose id
  space collides under pure-substring family matching can inject its own rule.
  Ollama's `name:tag` ids need this: `nomic-embed-text` is a substring of
  `nomic-embed-text-v2-moe:latest`, so the default matcher would false-resolve
  the wrong model's profile — Ollama injects a base-name-or-exact-tag matcher
  that closes the collision. A general consumer-extensibility seam, not an
  in-substrate special case.
- **Bedrock model-metadata binding + pricing/cost wiring + opt-in live
  availability.** `BedrockProvider` now resolves capabilities, request-shape
  constraints, token ceilings, and pricing through the model-metadata substrate.
  A bundled `bedrock_models.yaml` resource carries the **full** profile for
  non-Claude families (`amazon.nova-*`, `amazon.titan-*`, `meta.llama*`,
  `mistral.*`, `cohere.*`, `ai21.*`) and the **Bedrock-owned** facets (pricing,
  availability) of Claude-on-Bedrock; the Claude capabilities, output ceiling,
  context window, and Claude-5 `temperature` rejection are sourced from the
  **shared Claude sources** the native `AnthropicProvider` also composes — no
  duplication, no drift. This fixes vision detection for the multimodal
  non-Claude families the old substring list missed (Nova lite/pro/premier,
  Llama-3.2 vision, Pixtral), populates `max_input_tokens` for Bedrock (the input
  budget was previously dead), and replaces the hardcoded `validate_model` prefix
  whitelist with a data-sourced `available` read. `cost_usd` is now computed off
  the resolved per-Mtok `ModelPricing` on **both** the buffered and streaming
  paths (the stream path previously carried no cost), and `get_pricing` /
  `estimate_cost` are lit up for Bedrock. An opt-in
  `options["model_availability_live"]=true` validates against the account's live
  `ListFoundationModels` catalog (a model absent from the account resolves
  `False`); off by default so an inference-only IAM role — which lacks the
  distinct `bedrock:ListFoundationModels` control-plane permission — is never
  broken. `LLMStreamResponse` gains a `cost_usd` field (additive; only set on the
  final chunk when the provider sources pricing).
- **`model_limits` tooling `--provider`.** The bundled-resource reconciliation
  tool (`dataknobs_llm.tooling.model_limits`) gains `--provider {anthropic,bedrock}`
  (default `anthropic`, byte-identical to before). The drift semantic is
  per-provider: anthropic diffs the live Models-API output ceilings (with
  `--update`); bedrock diffs the `ListFoundationModels` available-model set and
  vision/streaming modalities against `bedrock_models.yaml` (a model AWS added, or
  one that gained vision). Bedrock `--update` is unsupported (its ceilings/pricing
  are not live-sourced) and its check is a clean no-op without control-plane
  access.
- **OpenAI model-metadata binding + provider pricing accessors.** `OpenAIProvider`
  now resolves capabilities, request-shape constraints, token ceilings, and
  pricing through the model-metadata substrate (a bundled `openai_models.yaml`
  resource → a corrected last-resort capability heuristic →
  `model_profile_overrides`), replacing the stale inline substring lists. This
  detects current families the old lists missed (`gpt-5` / o-series function
  calling, JSON mode, and vision), supplies per-model output ceilings and input
  context windows, and unifies pricing on `ModelPricing`. `ModelConstraints` gains
  a `param_remaps` field (a `{canonical: wire}` rename mapping) so the OpenAI
  reasoning families correctly send `max_completion_tokens` in place of
  `max_tokens`. The rename is applied by the new shared
  `LLMProvider._apply_param_remaps` at each provider's request-shaping choke point
  after `adapt_config` (OpenAI's and Anthropic's `_build_api_kwargs`, and Bedrock's
  `_build_converse_request` Converse path), so a family declaring a remap — via its
  profile or a consumer's `LLMConfig.constraints` override — is honored on any
  provider, not only the one that first needed it.
  New `LLMProvider.get_pricing(model=None)` (facts) and
  `LLMProvider.estimate_cost(response, model=None)` (convenience) make
  profile-sourced pricing reachable; `CostCalculator.calculate_cost` gains a
  `pricing=` parameter and its fallback table is migrated onto `ModelPricing`
  (per-million-token). Config-override wins over every facet. Additive for other
  providers (`get_pricing`/`estimate_cost` default to `None`; `param_remaps`
  defaults to empty).
- **In-loop conversation history compaction.** New
  `ConversationManager.compact_history(keep_recent_iterations, *, summarizer=None)`
  re-roots the active conversation path to bound a long tool loop's history
  before it overflows a model's input-context window. It retains the system
  prompt, the current-turn user message, and the most recent
  `keep_recent_iterations` **complete tool iterations**, and either drops the
  older ones (windowing, `summarizer=None`) or folds them into a single summary
  node (a `Summarizer` provided). Compaction happens only at whole-iteration
  boundaries, so a `tool_use` is never separated from its `tool_result` — the
  re-sent history always stays a valid message sequence. Dropped nodes are left
  in the tree (untraversed), consistent with `branch_from` semantics — no
  destructive prune. Additive; no change to existing `ConversationManager`
  methods.
- **Shared summarization seam.** New `dataknobs_llm.summarization` module
  (`summarize_messages`, `format_messages_for_summary`, the `Summarizer`
  Protocol, and the default `LLMSummarizer`, all re-exported from the package
  root) folds a run of messages into one summary string via a single
  `llm.complete`. It is the one place the prompt-fill + completion pattern lives,
  shared by `ConversationManager.compact_history` and (in `dataknobs-bots`)
  `SummaryMemory` — no re-implementation, one place to fix a prompt-safety or
  formatting concern.
- **Model input-context ceiling resolution.** `ModelConstraints` gains
  `max_input_tokens` (the model's input/context-window size, informational — not
  clamped). `AnthropicProvider` resolves it from the live Models API
  `max_input_tokens` column (cached, TTL-refreshed, same machinery as the output
  `max_tokens` ceiling) with a bundled fallback resource; the bundled resource is
  now nested (`{max_tokens, max_input_tokens}` per model) with the loader tolerant
  of the legacy flat form, and the reconciliation tooling carries the input
  column through `--update`. Non-Anthropic providers leave it `None`. Consumers
  read it (e.g. to size a proactive history-compaction budget) or override it via
  `LLMConfig.constraints`.
- **Claude 5 family model support (Opus 5 and siblings).** Capability
  auto-detection now recognizes the Claude 5 generation family names
  (`claude-fable`, `claude-mythos`, and the `claude-5` marker) across both
  `AnthropicProvider` and `BedrockProvider`. These names carry no
  `opus`/`sonnet`/`haiku` token, so they were previously mis-detected as lacking
  vision / function calling / JSON mode. The bundled Anthropic model-limits
  resource adds `claude-opus-5` (128k output, 1M input) and corrects the
  input-context ceiling of the current 1M-context models to `1000000`.
- **Unified model-metadata substrate (`dataknobs_llm.llm.model_profile`).** A
  single `ModelProfile` record holds every model-keyed facet (context window,
  output-token ceiling, capabilities, rejected params, param remaps, pricing,
  availability, aliases), resolved through one `LayeredModelProfileResolver`
  whose ordered `ModelMetadataSource`s merge **facet-by-facet, highest precedence
  first** (`merge_partials` — override, not union; a present empty `frozenset()`
  is an authoritative "known none" that beats a lower-precedence guess, distinct
  from `None` = "unknown"). Ships the built-in sources (`CallableModelMetadataSource`,
  `ConfigOverrideSource`, `BundledResourceSource`) plus the consumer-extensible
  `model_metadata_sources` registry, so an in-house gateway / proxy can register a
  source without a dataknobs release. This collapses the "each provider
  hand-maintains scattered literals that go stale every vendor release" pattern
  into one operation applied as a per-provider *binding*. `AnthropicProvider` is
  the first adopter: its capability / constraint / ceiling detection now reads a
  resolved `ModelProfile` (live Models-API cache → bundled resource → heuristic,
  with a config override on top) — a behavior-preserving refactor of the existing
  detection, no change to `get_capabilities` / `get_constraints` / `validate_model`
  results.
- **`LLMConfig.model_profile_overrides`.** New loose-mapping field: the
  highest-precedence layer of the substrate, letting a consumer supply or correct
  any model facet (capabilities, ceilings, rejected params, pricing, …) per facet
  without a dataknobs release. Either a flat facet mapping (applies to the
  configured model) or a `{model_id: {facets}}` per-model mapping. Additive — absent
  by default (no override layer); complements the existing `LLMConfig.constraints`
  overlay.
- **`LiveApiSource` — generic live-vendor-API model-metadata source
  (`from dataknobs_llm.llm import LiveApiSource`, alongside its sibling built-in
  sources).** A reusable `ModelMetadataSource` any
  provider serving live model metadata can compose: it wraps an async
  `list_models()` + a `(api_object) -> ModelProfile` extractor and carries a
  process cache with **TTL-gated** refresh (a fresh cache is a no-op; ≤1 poll per
  TTL per event loop), **per-loop-locked** dedup (concurrent cold-cache callers
  coalesce into one poll; locks/timestamps weak-keyed on the loop object so a
  collected loop's state is evicted), a **bounded** poll (`refresh_timeout`), and
  **source-aware non-degradation** (a transient refresh failure leaves a
  known-good live value intact rather than dropping to the bundled fallback).
  `resolve` is a synchronous, I/O-free per-facet family-alias cache read, safe on
  the detect path. `AnthropicProvider` is migrated onto it — its former in-module
  live Models-API ceiling cache is absorbed into a per-provider `LiveApiSource`,
  so single-provider resolution is unchanged (verified by a committed
  golden-master snapshot over a model × cache-state × config matrix).

### Changed

- **HuggingFace capabilities are now resolver-sourced.** `get_capabilities()`
  reads the resolved model profile instead of the inline substring lists.
  Strictly more correct: the embedding-family widening now classifies
  `sentence-transformers/*`, `feature-extraction`, and the `minilm`/`bge`/`gte`/
  `e5`/`instructor` families the old bare `embedding` test missed (cross-encoder
  rerankers excluded via a `reranker` token); the embedding-family name markers
  (`minilm`/`bge`/`gte`/`e5`/`instructor`) match at **token** boundaries (so `e5`
  does not fire inside an unrelated `phase5` run); `EMBEDDINGS` and `CHAT` are
  structurally disjoint (an embedding
  repo is never silently chat-capable — embed is resolved first and suppresses
  chat, which also neutralizes the `instruct` ⇄ `instructor` collision); and the
  historical `chat`/`instruct`/`conversational` substring cases — including fused
  names such as `chatglm3` / `openchat` — are unchanged. HuggingFace's
  `complete` now routes its `parameters` through the shared request-shaping choke
  point (so a consumer's `constraints.rejected_params` / `param_remaps` are
  honored) and the hardcoded `max_new_tokens=100` output default is now a named
  constant — both **byte-identical** in normal use (no override → the same
  `parameters`, the same `100` default when the caller sets no `max_tokens`).
  `max_input_tokens` populates for HuggingFace where it was previously always
  dead, once a consumer overrides `context_window`.
- **Ollama capabilities are now live-first / data-sourced.** `get_capabilities()`
  reads the resolved model profile instead of hardcoded family-substring lists, so
  a model's tool / vision / code support tracks what the server reports (or the
  corrected heuristic infers) rather than a list that rots each release. Two
  intentional narrowings: a **dedicated embedding model** (the server reports
  `embedding` without `completion`, or the name carries `embed`) now correctly
  drops the chat capabilities and resolves an `EMBEDDINGS`-only set — previously
  every model, including embed-only ones, was reported as chat-capable; and
  `JSON_MODE` is now advertised for all completion models (Ollama's `format: json`
  is universal) rather than a hand-picked subset. `EMBEDDINGS` stays broadly
  available for completion models, so chat models do not lose it. Ollama's
  `complete` / `stream_complete` / `function_call` also route through the shared
  request-shaping choke point — a byte-identical no-op by default (Ollama has no
  output ceiling and no rejected params) but now honoring a consumer's
  `LLMConfig.constraints` override.
- **OpenAI requests are now shaped to the model family's rules.** With the OpenAI
  binding populating request-shape constraints, `complete` / `stream_complete` /
  `function_call` now route through the shared request-shaping choke point:
  `max_tokens` is clamped down to the model's output ceiling (clamp-and-warn),
  sampling params the family rejects are dropped (the reasoning families reject
  `temperature` / `top_p` — drop-and-warn), and the reasoning-family `max_tokens`
  → `max_completion_tokens` rename is applied. Previously OpenAI shaped nothing, so
  a request could truncate or 400 on these rules. An unknown model resolves an
  all-permissive profile and is shaped exactly as before;
  `LLMConfig.constraints` / `model_profile_overrides` are the escape hatches. A
  per-call keyword argument that names a *shaped* `LLMConfig` field — one the
  family drops, clamps, or remaps (`max_tokens=`, or `temperature=` on a
  reasoning model) — now routes through this same shaping rather than being
  appended raw, so it is clamped / dropped / renamed like a `config_overrides`
  value — this closes a double-key 400 (a raw `max_tokens` kwarg colliding with
  the renamed `max_completion_tokens`) and the reasoning-family drop bypass.
  Every other kwarg passes through to the wire untouched — both genuine wire-only
  params (e.g. `user`) and config fields whose wire form is richer than the
  canonical value (e.g. a `response_format` dict `{"type": "json_object"}`, which
  the narrow `str` config field cannot carry).
- **Bedrock requests now clamp/drop where the rules were dead, and
  `validate_model` is data-sourced.** With the Bedrock binding populating
  request-shape constraints for non-Claude families and `max_input_tokens` for
  all families, a previously-unclamped Bedrock request may now clamp `max_tokens`
  down to the model's output ceiling (the intended fix; `model_profile_overrides`
  is the escape hatch). Per-call `**kwargs` route through the same Converse
  request-shaping choke point as the OpenAI change above (a shaped config-field
  kwarg is clamped/dropped/remapped; a wire-only Converse param passes through).
  `validate_model` moves from a hardcoded vendor-prefix whitelist to the resolved
  `available` facet (a bug fix — the whitelist rejected nothing it should and the
  vision list mis-detected). Concretely, an id whose *vendor* segment is unknown
  but which begins with a region prefix (e.g. `us.<unknown-vendor>.model`)
  previously validated `True` merely for starting with `us.` / `eu.` / `apac.` /
  `us-gov.` and now resolves `False` (the region prefix is stripped and the bare
  vendor is checked against the resolved catalog); real cross-region ids such as
  `us.anthropic.claude-…` still validate via the `available` facet. Claude-on-Bedrock capability detection now reports
  the same set as the native Anthropic provider (adds `code` / `json_mode`),
  since both compose the shared Claude capability source — strictly widening.
- **The Anthropic live Models-API ceiling cache is now per-provider-instance**
  (each provider owns its own `LiveApiSource`) rather than a single module-global
  cache shared across all `AnthropicProvider` instances. Single-provider behavior
  is identical (golden-master verified). For deployments running multiple
  `AnthropicProvider` instances: each now refreshes its own cache (bounded by the
  same per-instance TTL) instead of sharing one poll, and instances on distinct
  accounts no longer share ceiling entries keyed only by model id — a correctness
  improvement (no cross-account leakage). The runtime-discovered-rejected-params
  self-correction cache is unaffected (remains process-global).

### Fixed

- **`AnthropicProvider` now honors a `model_profile_overrides.pricing` override.**
  It previously had no `_detect_pricing` override, so the base `None` default
  silently dropped a consumer-declared pricing override — `get_pricing` /
  `estimate_cost` stayed `None` even when the consumer supplied a price table.
  It now reads the `pricing` facet off its resolved profile (like every other
  substrate-bound provider), so the documented override path works. Anthropic
  sources no pricing of its own, so the default is still `None`; only a
  consumer-supplied override changes behavior.
- **`OpenAIProvider.validate_model` now honors a `model_profile_overrides.available`
  pin.** It always listed the Models API, silently ignoring a consumer's
  `available` override — the one substrate-bound provider that did not honor the
  pin (HuggingFace / Ollama / Bedrock all did). The pin-honoring is now the shared
  `ProfileDetectionMixin.validate_model` template (a substrate-bound provider whose
  profile has no source populating `available` overrides only the probe via
  `_probe_model_available`), so a private-gateway / known-live-endpoint consumer
  can skip the round-trip uniformly. No OpenAI source sets `available`, so with no
  pin the behavior is byte-identical (always list, check membership).
- **`AnthropicProvider.validate_model` no longer rejects every current model.**
  It matched against a hardcoded version whitelist that predated Claude 4, so it
  returned `False` for every model shipped since. It now queries the provider's
  live Models API (mirroring `OpenAIProvider`), bounded by the model-limits
  refresh timeout and fail-soft to `False` on any error, matching an exact id or
  a configured family alias. An invitation-only model absent from the account's
  listing correctly resolves to `False`.
- **Claude 5 temperature-rejection list was missing a family member.** The
  Claude 5 generation rejects an explicit `temperature`, but the internal
  rejector list omitted `claude-mythos-5` — a request to it forwarded
  `temperature` and was rejected by the API instead of having the parameter
  dropped. It is now listed alongside the other Claude 5 family members.

- **`TokenCounter.estimate_tokens` / `estimate_messages_tokens` tolerate `None`
  content.** Estimating a real tool-loop history previously crashed with a
  `TypeError` because an assistant message that carried only tool calls has
  `content=None`; `None`/empty text now counts as `0` tokens.

- **Distinct context-window-overflow exception.**
  `ContextLengthExceededError` (`dataknobs_llm.exceptions`), a `ValidationError`
  subclass, is now raised when a request's input exceeds the model's maximum
  context length (a 400 that previously surfaced as the generic
  `ValidationError`). The shared status dispatch identifies overflow by a
  machine `code` (OpenAI) or a conservative message marker (all providers),
  staying narrow so an unrelated 400 remains a plain `ValidationError`. Purely
  additive — because the new type *is a* `ValidationError`, every existing
  `except ValidationError` keeps matching; catch the narrower type to react to
  overflow specifically. The original vendor SDK error is preserved on
  `__cause__`.
- **Token-budget truncation signal.** New `LLMResponse.truncated` /
  `LLMStreamResponse.truncated` boolean (default `False`) that every provider
  populates when generation is cut off at the token budget — Anthropic
  (`stop_reason == "max_tokens"`), OpenAI (`finish_reason == "length"`), Ollama
  (`done_reason == "length"`), and Bedrock (`stopReason == "max_tokens"`). A
  truncated response is incomplete; most dangerously a truncated tool-call turn
  carries partial arguments that look well-formed. A shared base
  `_warn_if_truncated()` hook (wired into `_analyze_response` and every
  streaming final-chunk assembly) logs a `warning` on a truncated tool-call
  turn and `info` on plain text, so the signal surfaces once and consistently
  across the `complete`, `stream_complete`, and deprecated `function_call`
  paths of every provider. HuggingFace's inference path exposes no stop-reason
  signal, so `truncated` stays `False` there.
- `normalize_claude_stop_reason()` in `dataknobs_llm.llm.base` — the shared
  Claude-family stop-reason normalizer used by both the Anthropic and Bedrock
  adapters (Bedrock runs Claude, so the two share the vocabulary verbatim).
- **Shared message-sequence utility** `dataknobs_llm.llm.message_sequence` — a
  provider-agnostic home for structural conversation-history invariants,
  expressed as pure functions over `list[LLMMessage]` (never mutating the
  input). Ships `pair_orphan_tool_calls()` (pair a dangling assistant
  `tool_use` with a synthetic `tool_result` so the request is valid on every
  backend — Anthropic 400s on a dangling `tool_use`) and `tool_call_signature()`
  (the canonical `(name, sorted-params-json)` duplicate-detection key, shared by
  the pairing repair and reasoning-loop duplicate-break guards so they agree by
  construction).
- **Configurable mid-conversation system-message policy for Anthropic** via
  `LLMConfig.options["system_message_policy"]`: `inline` (**default** — convert
  a mid-conversation `role="system"` message to a `user` message at its
  position, consolidating content blocks so the request stays valid: no
  consecutive same-role turns, and `tool_result` blocks kept first per
  Anthropic's ordering rule), `hoist` (legacy — merge into the top-level
  `system` param), `warn` (log then hoist), `reject` (raise `ValidationError`).
  An unknown policy fails closed at provider construction. Whether a family
  accepts an inline system message reads from the `ModelConstraints.accepts_inline_system`
  datum (`False` for Anthropic).
- **`max_tokens` is clamped to the model's output ceiling** (and rejected
  sampling params dropped) at a **shared, provider-agnostic choke point.** The
  S1 `ModelConstraints.max_tokens_ceiling` datum is wired through a new base
  `LLMProvider._apply_request_constraints()` that shapes the runtime config in
  canonical space (before any provider `adapt_config`): when a request's
  `max_tokens` exceeds the model's ceiling it clamps down to the ceiling
  (clamp-and-warn, never silent), and it drops any family-rejected sampling
  param (e.g. Claude 5's `temperature`). Because the shaping is provider-
  agnostic, the **same** clamp/drop serves both Claude providers — the native
  Anthropic Messages API **and** Amazon Bedrock Converse (Claude-on-Bedrock) —
  with no per-provider duplication; the shared Claude family knowledge (the
  bundled ceiling resource + the Claude-5 `temperature` rule) lives in
  `llm/providers/_claude_shared.py`. Clamping *down* is always a valid request,
  so this pre-empts the output-truncation / 400 class at source rather than
  recovering from it. On the native Anthropic endpoint the ceiling is **resolved
  dynamically** from the live Models API (`max_tokens`), cached per process and
  refreshed on a configurable TTL (`options["model_limits_ttl"]`, default
  `3600`s; at most one `models.list()` per TTL per event loop, never per
  request), with each poll independently bounded by
  `options["model_limits_refresh_timeout"]` (default `10`s) so a *hung* control
  plane cannot stall the request path. It falls back to the maintained bundled
  resource (`llm/providers/data/anthropic_model_limits.yaml`) — the same
  resource Bedrock uses (it has no Models API) — when the live API is
  unavailable, and a known-good dynamic value is never degraded back to the
  resource on a transient failure. The dynamic cache and the resource share one
  family-matching rule, so a bare-alias request resolves a dated cache/resource
  key and vice versa. Dynamic resolution can be disabled with
  `options["model_limits_dynamic"] = false` (resource-only) or forced with
  `await provider.refresh_model_limits()`; `initialize()` performs no network
  I/O — the ceiling is refreshed lazily at the first request boundary. Always
  config-overridable via `LLMConfig.constraints={"max_tokens_ceiling": N}`
  (per-field overlay, always wins over the dynamically-resolved value). The
  bundled resource is kept honest by a maintainer tool
  (`bin/update-model-limits.sh --check` / `--update`, key-gated). Additive and
  non-breaking: an unknown model resolves to `None` (permissive, unchanged), and
  the default `max_tokens` (`1024`) is below any real ceiling, so the
  overwhelming majority of requests are byte-identical.
- **`EchoProvider.set_response_delay(float | Callable[[messages], float])`** —
  a testing construct that simulates provider response latency. The delay is
  awaited once inside `complete()` (so it also covers `stream_complete`, which
  delegates) *before* the response is resolved. The callable form receives the
  normalized message list and returns the seconds to sleep, so a test can slow
  only a targeted call (e.g. a synthesis re-call carrying tool observations)
  while leaving others instant — driving timeout / deadline paths
  deterministically with real constructs instead of mocks.

### Changed

- **Anthropic mid-conversation `role="system"` messages default to `inline`
  (was silently hoisted).** A **leading** system prompt still always hoists into
  the top-level `system` param (unchanged). A **mid-conversation** system
  message now inlines at its position by default, preserving its in-context
  meaning instead of becoming a standing global instruction. Set
  `options["system_message_policy"] = "hoist"` to restore the exact legacy
  request shape byte-for-byte. In-tree histories carry only leading system
  messages (which hoist under every policy), so the change affects external
  consumers that emit mid-conversation system messages.

- **`finish_reason` is now the canonical vocabulary (`stop` / `length` /
  `tool_calls`) for every provider.** The Claude-family providers (Anthropic,
  Bedrock) normalize their raw stop reason onto it (`max_tokens` → `length`,
  `tool_use` → `tool_calls`, `end_turn`/`stop_sequence` → `stop`); OpenAI and
  Ollama already emitted it. The raw provider value is preserved on
  `metadata["raw_finish_reason"]` for any caller that needs the exact token.
- `LLMResponse.truncated` was inserted between the `finish_reason` and `usage`
  fields. All in-tree construction uses keyword arguments; any external code
  constructing `LLMResponse` **positionally** past `finish_reason` must add the
  `truncated` argument or switch to keywords.
- **Vendor API errors now raise `dataknobs_common.exceptions` types across
  every provider.** Anthropic, OpenAI, Ollama, HuggingFace, and Bedrock now
  translate transport errors uniformly: a 429 →
  `RateLimitError` (carrying `retry_after` when the provider exposes it), a
  400 → `ValidationError`, and auth / permission / connection / timeout / any
  other status → `OperationError`. The original SDK / transport error is
  preserved on `__cause__`, and a non-vendor exception (a bug in caller code)
  propagates unchanged rather than being masked as an API error. The
  status→type policy lives once on `LLMProvider._dataknobs_error_for_status`,
  and the raise / stream-iteration choke points (`_raise_translated`,
  `_call_api`, `_iter_translated`) are shared on the base too; each provider
  contributes only a small SDK-specific extractor. Translation covers every
  entry point — `complete`, `stream_complete`, `embed`, and the deprecated
  `function_call` — and on the streaming path a vendor error is translated
  whether it surfaces at stream creation or mid-iteration. `retry_after` is
  parsed from either form the `Retry-After` header permits (a number of
  seconds or an HTTP-date). Ollama's deprecated `function_call` falls back to
  prompt-based calling only for the genuine "model lacks the native tools API"
  `400` signal — a rate-limit / auth / transport error surfaces as its
  dataknobs exception instead of triggering a second request. **Backward
  compatibility:** any consumer that previously caught a *raw vendor type*
  around a provider call (`except openai.RateLimitError`, `except
  aiohttp.ClientResponseError`, `except botocore.exceptions.ClientError`, etc.)
  must now catch the corresponding `dataknobs_common.exceptions` type (the raw
  error remains reachable via `__cause__`). Domain-specific errors such as
  `ToolsNotSupportedError` (Ollama / HuggingFace) are unaffected — they are
  raised ahead of, and never flattened by, the translator.

## v0.6.7 - 2026-07-20

## v0.6.6 - 2026-07-15

### Security

- Bumped minimum `transformers` requirement from `>=5.3.0` to `>=5.5.0` to
  exclude versions affected by GHSA-fgcw-684q-jj6r / CVE-2026-5241 (CVSS 8.0,
  arbitrary code execution during LightGlue model initialization), fixed in
  5.5.0. Flagged at the floor resolve by the `dependency-update` workflow.
- Bumped minimum `torch` requirement from `>=2.12.0` to `>=2.13.0` to sweep the
  transitive `setuptools` floor past PYSEC-2026-3447 / CVE-2026-59890 (CVSS 6.1,
  `MANIFEST.in` glob path traversal in `setuptools.FileList`), fixed in
  setuptools 83.0.0. torch 2.12.0 pins `setuptools<82` (floor-resolving to the
  vulnerable 81.0.0); torch>=2.13.0 requires `setuptools>=77.0.3` with no upper
  cap, letting the floor resolve reach the fixed 83.0.0. The still-unfixed
  GHSA-rrmf-rvhw-rf47 (`torch.jit.script`, not called from this codebase)
  remains accepted; the inline floor comment in `pyproject.toml` records the
  rationale.

## v0.6.5 - 2026-07-07

### Added

- `BedrockProvider` — an Amazon Bedrock LLM provider registered as
  `"bedrock"`, serving **both** chat/completion (via the unified Converse
  API) and embeddings (Amazon Titan / Cohere via `invoke_model`) from a
  single provider. Authentication is via the AWS credential chain (IAM
  role, environment, or shared config) — there is no API key; region,
  endpoint, explicit credentials, and Bedrock guardrail settings are
  supplied through `LLMConfig.options`. Streaming, tool use, and
  cross-region inference-profile model ids are supported. The provider
  reuses the shared, loop-safe `dataknobs_common.aws.create_aioboto3_session`
  factory (warmed for `bedrock-runtime`), so session construction never
  blocks the event loop, and opens its per-operation `bedrock-runtime`
  clients through the shared `AwsSessionConfig.to_session_client_kwargs()`
  builder — so every `complete` / `function_call` / embed call carries an
  explicit socket read timeout (`LLMConfig.timeout`, default `60`s), retry /
  connection-pool tuning, and the `endpoint_url` / `use_ssl` handling shared
  with every other AWS consumer. `stream_complete` decouples its per-read
  (inter-chunk) timeout from the whole-response budget via the
  `stream_read_timeout` option (default: boto's `60`s), since applying the
  total `timeout` as a per-read timeout would kill a stream on a long
  inter-token pause. Embedding knobs are configurable via `options`:
  `normalize` (Titan), `input_type` (Cohere — `search_query` at query time),
  and `embed_max_concurrency` (bounds Titan's per-text `invoke_model` fan-out
  so a large batch cannot trip throttling; defaults to
  `max_pool_connections`). Invalid numeric options (e.g. a non-integer
  `embed_max_concurrency`) raise `ConfigurationError` naming the option.
  Capability detection reports embedding-only models as `EMBEDDINGS` only
  (they no longer advertise chat / streaming / text-generation). Partial
  explicit AWS credentials fail closed at construction. `BedrockProvider`
  is exported from the package root; `BedrockConverseAdapter` from
  `dataknobs_llm.llm`. Install the async transport with
  `pip install 'dataknobs-llm[bedrock]'` (composes
  `dataknobs-common[aws]`; `aioboto3` is lazy-imported, so the base install
  is unaffected).

### Security

- Bumped minimum `transformers` requirement (extra: `embeddings`) from
  `>=5.0.0` to `>=5.3.0` to exclude GHSA-29pf-2h5f-8g72 (CVSS 7.8),
  fixed in 5.3.0 and flagged at the floor resolve by the
  `dependency-update` workflow. The bump preserves the prior
  GHSA-69w3-r845-3855 (CVSS 6.5) floor and the earlier CVE sweep
  (highest CVSS 9.0: PYSEC-2023-300). The inline floor comment in
  `pyproject.toml` records the rationale.

## v0.6.4 - 2026-06-23

## v0.6.3 - 2026-06-22

### Added

- `ExecutionTracker` composes an in-process `CallbackRegistry`. Every
  `record(...)` / `record_async(...)` fires the `execution:record` topic
  (`EXECUTION_RECORD_TOPIC`) on the lazily constructed
  `execution_callbacks` registry with a
  `{tool_name, success, duration_ms, error}` payload. For cross-replica
  fan-out, compose `execution_callbacks.also_publish_to(...)` and drive
  recording through `record_async` — it fires via `fire_async`, so bus
  delivery is awaited correctly from inside a running event loop.
  `ToolRegistry.execute_tool` records via `record_async`, so tracked
  tool execution gets fan-out for free; sync `record(...)` with fan-out
  composed inside a running loop is rejected (use `record_async`). The
  existing `record / query / get_stats / clear / __len__` surface is
  unchanged. Advertises `Capability.EXECUTION_TRACKING` /
  `CALLBACK_REGISTRY`.
- `dataknobs_llm.intent` module — pluggable intent-classification
  surface for any LLM-layer consumer that needs to route user input
  by intent (tool routers, reasoning strategies, RAG query
  classifiers, downstream packages with wizard or routing flows that
  consume an `intent_detection:` block). `IntentClassifier` is a small
  `@runtime_checkable` Protocol with one async
  `classify(message, intents, **kwargs) -> IntentMatchResult`
  method. `IntentSpec` and `IntentMatchResult` are frozen
  dataclasses; `IntentMatchResult.confidence: float | None` is
  reserved for future calibrated-confidence classifiers (the
  built-in keyword / JSON-output LLM / composite / negation-filter
  classifiers return `None`).
- `KeywordIntentClassifier` — rule-based classifier with injectable
  `vocabulary` and `tokenizer`. Default tokenizer is
  `default_word_boundary_tokenizer` (word-boundary regex): a bare
  vocabulary entry `"yes"` matches a standalone `"yes"` but not the
  `"yes"` substring of `"yesterday"`. Inject a custom tokenizer for
  I18N / fuzzy / N-gram / morphological matching.
- `LLMIntentClassifier` — LLM-backed classifier with injectable
  `llm: AsyncLLMProvider | None` and `prompt_template`. Lenient
  response parsing accepts both the `DEFAULT_LLM_PROMPT_TEMPLATE`
  JSON shape (`{"intent": ..., "extracted": ...}`) and a bare
  intent ID matched against the configured intent names. The
  extracted payload is coerced to the documented `str | None` shape
  (single-element list / number / bool is coerced; multi-element
  list / dict drops to `None`). Prompt intent-list ordering follows
  caller order rather than set-iteration order for prompt-cache hit
  rate and LLM-eval reproducibility. Provider errors are absorbed
  with a warning so an LLM outage returns no-match rather than
  crashing the caller; `asyncio.CancelledError` propagates.
- `CompositeIntentClassifier` — chains backends with
  `"first_match"` (default) or `"vote"` strategies. First-match is
  the standard "keyword first, optional LLM fallback" shape:
  `CompositeIntentClassifier([KeywordIntentClassifier(),
  LLMIntentClassifier()])`. Vote queries every backend and breaks
  ties by classifier order. Construction with an empty
  classifier list raises `ValueError`.
- `NegationFilter` — decorator wrapping any `IntentClassifier` to
  drop matches when
  `dataknobs_llm.extraction.grounding.has_negation` fires on the
  message. Constructor takes `negation_keywords` (defaults to
  `DEFAULT_NEGATION_KEYWORDS`) and an optional `suppress_intents`
  whitelist (`None` suppresses all matches under negation). A
  `NegationFilter`-suppressed match carries `rule_based=False`
  (suppression is post-classify, not a rule match in its own
  right).
- `intent_classifier_backends` —
  `PluginRegistry[IntentClassifier]` in `dataknobs_llm.intent`
  mirroring the shape of
  `dataknobs_common.events.event_bus_backends`,
  `dataknobs_common.locks.lock_backends`, and
  `dataknobs_common.ratelimit.rate_limiter_backends`. Built-in
  factories (`"keyword"`, `"llm"`, `"composite"`) auto-register at
  import; consumers register their own backends (embedding
  similarity, fuzzy match, locale-specific keyword variants) under
  any name. The registry is parametrized with
  `validate_type=IntentClassifier` so an out-of-tree factory
  returning a non-conforming instance fails at `create()` time
  rather than at first use; `not_found_kind="intent_classifier"` +
  `not_found_exception=ValueError` preserves a plain `ValueError`
  (not the `NotFoundError` default) on unknown name. Conforms to
  `BackendRegistry` for `isinstance` checks. `IntentClassifierFactory`
  typealias preserved.
- `create_intent_classifier(name, config=None)` factory — resolves
  a registered backend by name through
  `intent_classifier_backends.create(key=name, config=...)` (the
  explicit-key mode of `PluginRegistry.create`, since no
  `config_key` is configured). Raises `ValueError` listing every
  registered backend on unknown name; the message shape is
  `Unknown intent_classifier: <name>. Available backends:
  <sorted-keys>` — same shape produced by `create_event_bus` /
  `create_lock` / `create_rate_limiter` for their respective kinds.
  Factory failures (invalid config, missing required fields, etc.)
  are wrapped in `OperationError` with the originating exception
  preserved on `__cause__`. Composite child specs are themselves
  `{"classifier": <name>, "config": {...}}` mappings; a child
  missing the `classifier:` discriminator raises rather than
  silently dropping.
- `create_intent_classifier_async(name, config=None)` — async
  counterpart to `create_intent_classifier` that dispatches via
  `intent_classifier_backends.create_async(...)` so an out-of-tree
  classifier whose factory exposes `from_config_async` (or returns
  an awaitable) is detected and awaited. Built-in classifiers
  construct synchronously; the async shim returns the same
  instance type as the sync shim for identical input.
- Package-root re-exports for `dataknobs_llm.intent`:
  `DEFAULT_VOCABULARY`, `DEFAULT_LLM_PROMPT_TEMPLATE`,
  `DEFAULT_NEGATION_KEYWORDS`, `DEFAULT_AFFIRMATIVE_SIGNALS`,
  `DEFAULT_NEGATIVE_SIGNALS`, `word_in_text`, and
  `default_word_boundary_tokenizer`. The single-token English
  yes/no vocabularies live in `dataknobs_llm.intent.defaults` under
  these public names; downstream consumers needing the same
  primitives for boolean recovery or analogous text-classification
  tasks import them from here directly.
- `KeywordIntentClassifier` `phrase_priority` mode — keyword-only
  constructor kwargs `phrase_priority: bool = False` and
  `phrases: Mapping[str, frozenset[str]] | None = None`. When opted
  in, multi-word phrase matches beat single-word matches; two
  intents tying at the same tier (both phrase-matched or both
  word-matched only) resolve to
  `IntentMatchResult(intent=None, ...)` rather than iteration-order
  first-match-wins. Default off — every call site without the opt-in
  keeps the first-match-wins iteration semantic.
  `dataknobs_llm.extraction.grounding.detect_boolean_signal` opts in
  so multi-word affirmative/negative phrases beat single-word
  matches; its public `bool | None` verdict is unchanged.

### Fixed

- **`SqliteEmbeddingCache.initialize` no longer blocks the event loop
  creating the cache directory.** It created the database's parent
  directory with a synchronous `mkdir` on the running loop; the `mkdir` is
  now offloaded via `asyncio.to_thread`. Behavior is unchanged.

### Security

- Acknowledged GHSA-rrmf-rvhw-rf47 (CVSS 5.3, local memory corruption
  via `torch.jit.script`) against the `torch>=2.12.0` floor (extra:
  `embeddings`), flagged at the floor resolve by the
  `dependency-update` workflow. The advisory affects all versions
  through 2.12.0 with no upstream fix. Risk accepted:
  `torch.jit.script` is not called from this codebase — `torch`
  enters only via the `transformers` embeddings extra, which uses
  eager-mode execution. The inline floor comment in `pyproject.toml`
  records the same rationale so future audits surface the accepted
  state rather than re-triaging the finding.

- Bumped minimum `aiohttp` requirement (extras: `ollama`,
  `huggingface`) from `>=3.13.4` to `>=3.14.1` to extend the prior
  `<=3.13.3` CVE sweep (highest CVSS 9.1: GHSA-63hf-3vf5-4wqf)
  through the full `<3.14.x` floor-resolve advisory set. The two
  named highs are GHSA-hg6j-4rv6-33pg (CVSS 6.6, cross-origin
  redirect cookie leakage on the per-request `cookies=` kwarg) and
  GHSA-jg22-mg44-37j8 (CVSS 6.4, `CookieJar.load()` deserialization);
  both were already triaged unreachable from this codebase (outbound
  HTTP uses header-based auth, the advisory's safe pattern, and
  `CookieJar.load()` is never invoked) but bumping clears the
  floor-resolve audit regardless. Fixes land across 3.14.0 and
  3.14.1, hence `>=3.14.1` as the floor. The bump was previously
  blocked by `aioresponses 0.7.8` not passing the `stream_writer`
  kwarg to `aiohttp.ClientResponse` introduced in aiohttp 3.14;
  unblocked by the workspace move off `aioresponses` to an
  in-process `aiohttp.web` test server in the bots package.

## v0.6.2 - 2026-06-06

### Added

- **Seed-aware metadata API on `ConversationManager`**
  (`dataknobs_llm.conversations`). `ConversationManager` carries
  metadata in two buckets: the live `state.metadata` (the unit of
  persistence) and an internal initial-metadata seed bucket. On the
  first `add_message`, the seed bucket is passed *by reference* into
  `ConversationState.metadata`, so post-first-materialization the two
  attributes name the same dict. `resume()` aliases the seed bucket to
  the loaded `state.metadata` so post-resume has the same shape — the
  two-bucket model is a pre-state distinction only; post-state the
  buckets are the same dict object. The existing
  `set_metadata` / `update_metadata` / `remove_metadata` family writes
  only to the live bucket, so it silently no-ops pre-state — by
  design, paired with the post-state-only `metadata` property
  (whose own pre-state return is `{}`). The new
  `seed_metadata(key, value)` / `update_seed_metadata(updates)` /
  `remove_seed_metadata(key)` / `get_seed_metadata(key=None)` family
  crosses the pre-/post-state boundary: pre-state the writers touch
  the seed bucket (the only bucket that exists), and post-state they
  touch the shared dict once. `await add_seed_metadata(key, value)` is
  the async, persisting analogue of `add_metadata` — pre-state it
  writes the seed bucket without raising, post-state it writes and
  immediately persists via `save()`. The `_writable_buckets()` /
  `_readable_bucket()` private generator helpers name the two-bucket
  abstraction once so the five public methods share one shape. The
  existing metadata methods are unchanged; each carries a `See Also:`
  pointer to its seed sibling so the gap is discoverable from the
  existing surface. None of the sync seed-* writers auto-persist —
  they match the existing sync non-persisting contract.
- **Public `ConversationManager.save()`** — durably persists the
  current state to storage. The metadata-method docstrings (existing
  AND seed-aware) already referenced `save()` as the public escape
  hatch for persisting sync writes; the method now exists. Delegates
  to the pre-existing private `_save_state()`. Silent no-op pre-state
  (nothing to persist).

### Fixed

- **`get_metadata` / `get_seed_metadata` now reject orphan `default`**.
  Pre-fix, `get_metadata(default="x")` (no `key`) silently discarded
  the default and returned the whole bucket dict — a quirk inherited
  from `dict.get` but ambiguous here because `key` is `Optional`. A
  consumer writing `manager.get_seed_metadata(default={"fallback": True})`
  (thinking "give me the bucket, or this fallback if empty") got `{}`,
  not the fallback. Passing `default` without `key` now raises
  `TypeError`. The normal `(key, default)` shape is unchanged. Pre-fix
  callers passing orphan `default` were silently buggy; the strict
  contract surfaces them at the call site.
- **`ConversationManager.resume()` now aliases the seed bucket to the
  loaded `state.metadata`**. Pre-fix, a resumed manager carried two
  divergent dicts — `_initial_metadata` was empty `{}` while
  `state.metadata` carried the loaded data. A post-resume
  `seed_metadata` write reached the empty seed bucket, but that
  bucket was never consumed again, so the write was effectively dead
  on the resume path. The alias makes the two attributes name the
  same dict object, matching the post-first-materialization shape —
  the two-bucket model collapses post-state across the entire
  lifecycle. No public-API change; consumers that read `state.metadata`
  or `get_seed_metadata()` see the same value before and after the
  fix when only `state.metadata` was populated, but
  `seed_metadata`/`update_seed_metadata`/`add_seed_metadata` writes
  on a resumed manager are now operationally meaningful.
- **`ToolRegistry.execute_tool` now forwards `_`-prefixed internal
  params to tools that accept `**kwargs`**. The method's docstring
  promised `_context` was passed to the tool but excluded from
  execution records; the implementation only honoured the
  exclusion-from-records half, silently stripping internal params
  before calling `tool.execute`. A `ContextAwareTool` invoked through
  the registry ran with the empty fallback context. The fix inspects
  the tool's `execute` signature: tools declaring `**kwargs` (chiefly
  `ContextAwareTool`) receive forwarded internal params; plain tools
  whose signatures don't accept `**kwargs` continue to receive only
  the non-`_` params (forwarding would otherwise raise `TypeError`).
  Records continue to exclude `_`-prefixed params, preserving the
  existing observability contract.
- **`ToolRegistry.execute_tool`'s tool-name parameter is now
  positional-only.** Pre-fix the signature was
  `execute_tool(self, name, **kwargs)`, so a tool whose parameters
  dict carried a `"name"` key (extremely common — user names, file
  names, target names) would collide with the positional `name` and
  raise `TypeError: got multiple values for argument 'name'`. The
  `/` positional-only marker lets `kwargs` freely include `name`.
  Surfaced when DynaBot routed its tool dispatch through the
  registry; the existing test suite did not exercise it because the
  pre-existing call sites used tool params like `operation` / `a` /
  `b` / `query` that didn't collide.

## v0.6.1 - 2026-06-02

### Added

- **History-redaction primitive** (`dataknobs_llm.conversations`):
  `HistoryRedaction` is a frozen `StructuredConfig` of
  `pattern` + `replacement`, eagerly compiled at construction so an
  empty `pattern` raises `ValueError` and an invalid regex raises
  `re.error` — both at config-load.
  `compile_history_redactions(redactions)` harvests the cached compiled
  patterns into `(compiled_pattern, replacement)` tuples for hot-path
  reuse, and `apply_history_redactions(messages, patterns, *, role_of,
  content_of, replace_content, redact_roles=frozenset({"assistant"}))`
  is shape-generic over an accessor trio so callers drive one
  implementation for any element shape — an `LLMMessage` here, a plain
  dict in `dataknobs-bots` memory backends.
  `apply_history_redactions_to_dicts` is the dict-shape convenience
  wrapper. Non-eligible-role elements pass through by identity (no
  shallow copy).
- **`HistoryRedactionMiddleware`** (`dataknobs_llm.conversations`).
  New `ConversationMiddleware` that rewrites assistant-role message
  content in `process_request` before it reaches the provider;
  `process_response` is a passthrough, so the fresh LLM response keeps
  its full citation set for rendering. Persisted conversation-tree
  nodes are never mutated — redaction is scoped to the in-memory
  message list this turn forwards to the LLM. Constructor accepts
  either a sequence of typed `HistoryRedaction` instances (the
  preferred shape — reuses the list a memory backend already carries)
  or the legacy ordered list of `{"pattern": <regex>, "replacement":
  <str>}` dicts; mixing the two in one call raises `TypeError`. Each
  dict spec is validated up front (missing `pattern` key or empty
  pattern raises `ValueError`). An optional `redact_roles=`
  defaults to `("assistant",)`. Non-content fields on the rewritten
  assistant message — `tool_calls`, `tool_call_id`, `name`,
  `function_call`, `metadata` — are preserved across the rewrite, so
  agent / tool-use loops keep their invocation and pairing fields
  intact. Patterns are applied in declared order: list the more
  specific pattern (a bracketed citation header) before the more
  general bare token, or the bare-token rule will consume the token
  inside the bracket and leave a malformed header.

### Security

- Bumped minimum `torch` requirement (extra: `embeddings`) from
  `>=2.9.0` to `>=2.12.0` to exclude PYSEC-2026-139 (CVSS 7.8,
  deserialization in the pt2 Loading Handler), flagged at the floor
  resolve by the `dependency-update` workflow. The OSV record's
  `last_affected: 2.10.0` makes 2.11.0+ unaffected per OSV semantics;
  2.12.0 was chosen as the latest stable. The bump preserves the
  prior sweep of PYSEC-2025-203/204/206 (fixed in 2.9.0),
  GHSA-887c-mr87-cxwp (CVSS 4.8, 2.8.0), GHSA-3749-ghw9-m3mg (CVSS
  3.3, 2.7.1), and CVE-2025-32434 (RCE in `torch.load`, 2.6.0).

## v0.6.0 - 2026-05-26

### Changed

- `LLMConfig` is now a frozen `StructuredConfig` (was a plain mutable
  dataclass). Fields can no longer be reassigned after construction — derive
  a varied config with `clone(**overrides)` instead. `from_dict` / `to_dict`
  are now inherited from the base.
  - `to_dict()` now emits **every** field, with unset optionals serialized as
    `None` (and `options` as `{}`), so that `from_dict(to_dict())` round-trips
    exactly. The previous hand-rolled `to_dict()` omitted `None`-valued fields;
    code that relied on those keys being absent must adjust. For a
    JSON-serialisable projection (enums rendered as their `.value`), use
    `to_json_dict()`.
  - `repr(config)` now masks `api_key` as `'***'` so the credential cannot leak
    to logs via `repr()` or an f-string. The stored value is unchanged and
    `to_dict()` still carries it for round-tripping.

### Added

- An `llm` resolver is registered into `config_registries`, so a raw `llm`
  config section (e.g. a bot's provider section) can be validated via
  `StructuredConfig.validate()` without constructing a provider.

### Security

- Bumped minimum `torch` requirement (extra: `embeddings`) from
  `>=2.8.0` to `>=2.9.0` to exclude PYSEC-2025-203 (CVSS 7.5),
  PYSEC-2025-204 (CVSS 7.5), and PYSEC-2025-206 (CVSS 5.3), flagged at
  the floor resolve by the `dependency-update` workflow. The bump
  preserves the prior sweep of GHSA-887c-mr87-cxwp (CVSS 4.8, 2.8.0),
  GHSA-3749-ghw9-m3mg (CVSS 3.3, 2.7.1), and CVE-2025-32434 (RCE in
  `torch.load`, 2.6.0). PYSEC-2026-139 (CVSS 7.8) has no upstream fix
  yet and remains flagged; it will be addressed when a fixed release
  ships.

## v0.5.14 - 2026-05-20

## v0.5.13 - 2026-05-18

## v0.5.12 - 2026-05-13

### Security
- Bumped minimum `transformers` requirement (extra: `embeddings`) from
  `>=4.53.0` to `>=5.0.0` to exclude GHSA-69w3-r845-3855 (CVSS 6.5),
  the first CVE not covered by the prior floor. 5.0.0 is the GA release
  fixing the new issue. Verified locally via `bin/dk pr --all` — the
  three transformers usage sites in
  `fsm_integration/resources.py` (`pipeline`, `AutoTokenizer`,
  `AutoModel`) are stable across the 4.x → 5.x boundary.
- Bumped minimum `torch` requirement (extra: `embeddings`) from
  `>=2.6.0` to `>=2.8.0` to exclude GHSA-887c-mr87-cxwp (CVSS 4.8,
  fixed in 2.8.0). The bump also sweeps GHSA-3749-ghw9-m3mg (CVSS 3.3,
  fixed in 2.7.1) and CVE-2025-32434 (RCE in `torch.load`, fixed in
  2.6.0). 2.8.0 was previously deferred for GA wheel coverage; coverage
  is now in place across supported platforms.

### Fixed
- Bumped minimum `pyyaml` requirement from `>=6.0` to `>=6.0.2` to
  exclude versions that lack cp312/cp313 wheels and fail to build from
  source against modern Cython (`'build_ext' object has no attribute
  'cython_sources'`). Surfaced by the floor resolve step in the
  `dependency-update` workflow.

## v0.5.11 - 2026-05-09

### Security
- Bumped minimum `aiohttp` requirement (extras: `ollama`, `huggingface`)
  from `>=3.8.0` to `>=3.13.4` to exclude 22 known CVEs (highest
  CVSS 9.1: GHSA-63hf-3vf5-4wqf), including CVE-2024-23334 / GHSA-5m98-qgg9-wh84.
- Bumped minimum `transformers` requirement (extra: `embeddings`) from
  `>=4.30.0` to `>=4.53.0` to exclude 16 known CVEs (highest CVSS 9.0:
  PYSEC-2023-300).
- Bumped minimum `jinja2` requirement from `>=3.1.0` to `>=3.1.6` to
  exclude versions affected by GHSA-cpwx-vrp4-4pq7, GHSA-gmj6-6f8f-6699,
  GHSA-h75v-3vvj-5mfj, and GHSA-q2x7-8rv6-6q7h.
- `torch>=2.6.0` (extra: `embeddings`) is unchanged. Two newer CVEs at
  CVSS 3.3 / 4.8 are tracked but the fix versions are 2.7.1-rc1 (not
  GA) / 2.8.0; will be revisited via the weekly CVE-audit workflow once
  GA wheels are available across supported platforms.

### Internal
- `FileSystemPromptLibrary._load_file` uses
  `dataknobs_common.config_loading.load_yaml_or_json`. Surface is
  `ValueError` for unsupported extensions, parse failures, and read
  errors. Empty / falsy parsed payloads collapse to `{}`.

## v0.5.10 - 2026-05-06

### Execution Layer

- `ParallelLLMExecutor` gains an opt-in `fail_fast` mode (default `False`,
  no behavior change for existing consumers). When enabled at the executor
  level (`__init__(fail_fast=True)`) or per call (`execute(...,
  fail_fast=True)` / `execute_mixed(..., fail_fast=True)` /
  `execute_sequential(..., fail_fast=True)`), the executor cancels
  remaining pending tasks on the first task failure. Cancelled tasks
  return `TaskResult(success=False, error=asyncio.CancelledError(...))`,
  distinguishable from completion-failures by the error type. Under
  `execute_sequential` the loop breaks on the first failure and the
  returned list is shorter than the input list (callers can detect
  short-circuit via `len(results) < len(tasks)`).
- `ParallelLLMExecutor` accepts `default_per_task_timeout`; `LLMTask` and
  `DeterministicTask` accept a per-task `timeout` override. When set,
  each task's body is bounded by `asyncio.wait_for`, returning
  `TaskResult(success=False, error=asyncio.TimeoutError(...))` on
  overrun. With `RetryConfig`, the timeout bounds each retry attempt
  individually (total elapsed across retries remains the consumer's
  responsibility). Sync `DeterministicTask` callables run on the thread
  executor and cannot be pre-empted mid-call; the awaiter stops waiting
  but the underlying thread continues until the function returns.

## v0.5.9 - 2026-04-29

### Test Infrastructure
- Postgres integration fixtures and the `test_storage_postgres.py` asyncpg
  call site now validate interpolated SQL identifiers via
  `dataknobs_common.testing.safe_sql_ident` (regex-validated; raises
  `ValueError` on anything outside `[A-Za-z_][A-Za-z0-9_]*`). The data-package
  conftest's `pg_database` lookup also moved from f-string interpolation to
  psycopg2 `%s` parameter binding for that string-literal site. Closes R1-01.

### Fixed
- `DataknobsConversationStorage` now propagates `state.metadata` into
  `Record.metadata` when persisting conversations. SQL backends with a
  dedicated metadata column (Postgres, Elasticsearch, etc.) can now
  index and query conversation metadata via
  `list_conversations(filter_metadata={...})` and
  `count_conversations(filter_metadata=...)`. Previously the metadata
  column was `NULL` on every conversation row and `metadata.<key>`
  filters returned no matches on those backends; in-memory backend
  behaviour is unchanged.

  Pre-fix rows in production Postgres databases remain queryable via
  `data->'metadata'`. To make pre-fix rows visible to `filter_metadata`
  on Postgres, run the following one-shot backfill (idempotent):

  ```sql
  UPDATE conversations
     SET metadata = data->'metadata'
   WHERE metadata IS NULL AND data ? 'metadata';
  ```

  (Substitute the actual table name if it isn't `conversations`.)

  Rows where `state.metadata` is an empty dict at save time have their
  metadata column set to `'{}'::jsonb`, not `NULL`. This is functionally
  equivalent to `NULL` for `filter_metadata` queries (no key matches an
  empty object) and matches the `Record.metadata` contract — no
  additional `WHERE` guard is needed on the consumer side.

  `state.metadata` is typed `Dict[str, Any]` and may contain
  JSON-serializable nested values (lists, dicts, numbers, booleans,
  strings, `None`); the in-tree wizard FSM persists nested state under
  `state.metadata["wizard"]`, and rate-limit/timing middleware write
  non-string scalars. On save, `_state_to_record` deep-copies
  `state.metadata` into `Record.metadata`, so post-save mutations of
  nested values do not leak into already-persisted rows. SQL backends
  with a dedicated metadata column index top-level keys;
  `filter_metadata={"key": value}` performs equality on the top-level
  value at that key, so nested-value filtering is outside the
  `filter_metadata` contract.
