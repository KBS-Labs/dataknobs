# Custom Reasoning Strategies

DynaBot's reasoning strategies are modular and extensible. You can implement, register, and select custom strategies entirely through configuration — no modifications to core DynaBot code required.

> **Migration note:** The strategy registry now uses `PluginRegistry` from
> `dataknobs-common`. Exception types have changed:
>
> - **Duplicate registration** now raises `OperationError` (was `ValueError`)
> - **Unknown strategy** now raises `NotFoundError` (was `ValueError`)
>
> Both are subclasses of `DataknobsError` from `dataknobs_common.exceptions`.
> Code that catches `ValueError` from `register_strategy()` or
> `create_reasoning_from_config()` should be updated.

## Built-in Strategies

| Strategy | Key | Use Case |
|----------|-----|----------|
| **Simple** | `simple` | Direct LLM call — fast, no tools |
| **ReAct** | `react` | Reason + Act loop with tool calls |
| **Wizard** | `wizard` | FSM-driven guided data collection |
| **Grounded** | `grounded` | Deterministic multi-source KB retrieval |
| **Hybrid** | `hybrid` | Grounded retrieval + ReAct tool use |

## Creating a Custom Strategy

### Step 1: Subclass `ReasoningStrategy`

```python
from dataknobs_bots.reasoning import ReasoningStrategy, StrategyCapabilities


class SummarizeReasoning(ReasoningStrategy):
    """Strategy that always summarizes the conversation so far."""

    def __init__(
        self,
        *,
        greeting_template: str | None = None,
        max_summary_tokens: int = 200,
    ) -> None:
        super().__init__(greeting_template=greeting_template)
        self.max_summary_tokens = max_summary_tokens

    async def generate(
        self,
        manager: Any,
        llm: Any,
        tools: list[Any] | None = None,
        *,
        system_prompt_override: str | None = None,
        **kwargs: Any,
    ) -> Any:
        # Add a summarization instruction to the prompt this reply is built on
        base = self._base_system_prompt(manager, system_prompt_override)
        instruction = (
            f"Summarize the conversation so far in at most "
            f"{self.max_summary_tokens} tokens."
        )
        return await manager.complete(
            system_prompt_override=f"{base}\n\n{instruction}",
            tools=tools,
            **kwargs,
        )
```

The only required method is `generate()`. It receives:

- **`manager`** — a `ReasoningManagerProtocol` (conversation history, `add_message()`, `complete()`, `stream_complete()`)
- **`llm`** — the bot's main LLM provider instance
- **`tools`** — list of registered tools (may be `None`)
- **`system_prompt_override`** — the system prompt this reply is built on, when the caller has one (a wizard stage passes its stage prompt), otherwise `None`. A strategy that forwards `**kwargs` to the manager can leave it in `**kwargs`; one that builds its own prompt names it and builds on `self._base_system_prompt(manager, system_prompt_override)`, which falls back to the conversation's system prompt. See [Used as a Wizard Stage](#used-as-a-wizard-stage).
- **`**kwargs`** — generation parameters (`temperature`, `max_tokens`, etc.)

**Tool execution:** Pass `tools=tools` to `manager.complete()` so the
LLM can see available tools. If the LLM returns `tool_calls` in its
response, DynaBot automatically executes them and re-calls the LLM —
your strategy does not need to handle tool execution itself. This
fallback loop runs after `generate()` returns, with configurable
iteration limits and timeouts (`max_tool_iterations`,
`tool_loop_timeout`).

Strategies that handle tool execution internally (like ReAct, which
runs its own reason-act loop) should consume the `tool_calls` before
returning, so DynaBot's fallback loop sees no pending calls and
becomes a no-op. Record any tool executions via
`self._tool_executions.append(ToolExecution(...))` so DynaBot can
fire `on_tool_executed` middleware hooks.

### Step 2: Override `from_config`

The `from_config` classmethod lets DynaBot create your strategy from a YAML/JSON config dict:

```python
from typing import Any


class SummarizeReasoning(ReasoningStrategy):
    # ... __init__ and generate as above ...

    @classmethod
    def from_config(cls, config: dict[str, Any], **kwargs: Any) -> "SummarizeReasoning":
        return cls(
            greeting_template=config.get("greeting_template"),
            max_summary_tokens=config.get("max_summary_tokens", 200),
        )
```

The `**kwargs` may contain context from DynaBot (e.g. `knowledge_base`). Ignore what you don't need.

#### `greeting_template` is universal, and it is checked

`ReasoningStrategy` documents `greeting_template` as a field *every* strategy
supports. That is not advice — `test_reasoning_greeting_contract.py` drives it
over `list_strategies()`, so registering your strategy brings it under the
same guard as the built-in five. There is nothing to opt into.

Two routes satisfy it, and you pick one:

| | What you write | What the guard checks |
|---|---|---|
| **Constructor keyword** (the pattern above) | `greeting_template` in `__init__`, forwarded to `super().__init__()`, and read back out of `config` in `from_config` | all three sites — omit any one and construction from config raises `TypeError` |
| **Typed config** | a config class inheriting `ReasoningConfig`, pointed at by `CONFIG_CLS` | nothing to write; the field is inherited |

```python
from dataclasses import dataclass
from dataknobs_bots.reasoning import ReasoningConfig


@dataclass(frozen=True, kw_only=True)
class SummarizeConfig(ReasoningConfig):
    max_summary_tokens: int = 200        # greeting_template is inherited
```

`greeting_template` is keyword-only, because a base field is declared ahead of
your own and a defaulted one would otherwise sit in front of any *required*
field you add. Your own fields need not be — but `kw_only=True` is what the
five shipped configs use, and it is the reason adding a field to
`ReasoningConfig` later cannot silently renumber yours.

**Prefer the typed-config route.** It is the one that cannot go wrong: the
field arrives by inheritance, so there is no site to forget. The constructor
route stays fully supported and stays checked — it is what the example above
uses — but it is three hand-written sites, and a strategy that got two of them
right and one wrong is exactly the failure this guard was added for.

Read the value back through `self.greeting_template`, never through
`self._greeting_template`. The property resolves both routes; the attribute is
only half of one.


### Step 3: Register the Strategy

```python
from dataknobs_bots.reasoning import register_strategy

register_strategy("summarize", SummarizeReasoning)
```

Registration should happen at application startup, before any bot configs reference the strategy.

### Step 4: Use It in Configuration

As the bot's primary reasoning strategy:

```yaml
llm:
  provider: ollama
  model: llama3.2

reasoning:
  strategy: summarize
  max_summary_tokens: 150
  greeting_template: "Hello! I'll summarize our conversation as we go."

conversation_storage:
  backend: memory
```

Or in specific wizard stages via per-state strategy injection:

```yaml
reasoning:
  strategy: wizard
  wizard_config:
    settings:
      tool_reasoning: single
    stages:
      - name: research
        reasoning: summarize          # Use custom strategy for this stage
        reasoning_config:             # Strategy-specific config
          max_summary_tokens: 100
        tools: [search_docs]
        transitions:
          - target: review
```

Any registered strategy can be referenced by name in a wizard stage's `reasoning`
field. The optional `reasoning_config` dict is forwarded to the strategy's
`from_config()`.

```python
bot = await DynaBot.from_config(config)
response = await bot.chat("Tell me about the project status", context)
```

## Optional Overrides

### `capabilities()` — Declare Autonomous Behavior

Override `capabilities()` to tell DynaBot what your strategy manages. This controls which orchestration steps DynaBot performs on your behalf.

```python
@classmethod
def capabilities(cls) -> StrategyCapabilities:
    return StrategyCapabilities(manages_sources=True, manages_tools=True)
```

| Field | Default | Effect When `True` |
|-------|---------|-------------------|
| `manages_sources` | `False` | DynaBot performs config-driven source construction via `add_source()`, and disables redundant `auto_context` on the knowledge base. |
| `manages_tools` | `False` | Strategy runs its own tool execution loop. In wizard stages, collected artifact context is pre-injected into the system prompt so the LLM can see collected data without making tool calls. |
| `ignores_tools` | `False` | Strategy never offers the tools it is given to the model (like grounded). A wizard stage that lists `tools:` under it is refused with a `ConfigurationError` naming the stage, rather than having its tools silently unused. |

Set `manages_sources=True` if your strategy uses retrieval sources (like grounded/hybrid). Set `manages_tools=True` if your strategy manages its own tool execution loop (like ReAct/hybrid). Set `ignores_tools=True` if your strategy replies without ever offering the model its tools (like grounded). Most custom strategies leave all three at the default.

### `get_source_configs()` — Custom Source Config Layout

If your strategy declares `manages_sources=True`, DynaBot reads source definitions from the config and calls `add_source()` for each one. By default, sources are read from a top-level `"sources"` key:

```yaml
reasoning:
  strategy: my_strategy
  sources:
    - name: kb
      source_type: vector_kb
```

If your strategy nests sources differently, override `get_source_configs()`:

```python
@classmethod
def get_source_configs(cls, config: dict[str, Any]) -> list[dict[str, Any]]:
    # Sources live under "retrieval.sources" in our config layout
    return config.get("retrieval", {}).get("sources", [])
```

### `add_source()` — Receive Constructed Sources

Required if `manages_sources=True`. DynaBot calls this for each source it constructs from config:

```python
def add_source(self, source) -> None:
    self._sources.append(source)
```

### `stream_generate()` — True Token-Level Streaming

The default `stream_generate()` wraps `generate()` and yields the complete response as a single chunk. Override for true streaming:

```python
async def stream_generate(
    self,
    manager: Any,
    llm: Any,
    tools: list[Any] | None = None,
    **kwargs: Any,
) -> AsyncIterator[Any]:
    async for chunk in manager.stream_complete(tools=tools, **kwargs):
        yield chunk
```

### `greet()` — Custom Greeting Behavior

The default renders `greeting_template` via Jinja2. Override for dynamic greetings:

```python
async def greet(
    self,
    manager: Any,
    llm: Any,
    *,
    initial_context: dict[str, Any] | None = None,
    tools: list[Any] | None = None,
    tool_runner: ToolCallRunner | None = None,
    **kwargs: Any,
) -> Any | None:
    # Generate a greeting using the LLM
    await manager.add_message(role="user", content="Greet the user briefly.")
    return await manager.complete(**kwargs)
```

`DynaBot.greet()` passes the bot's `tools`, a `tool_runner` for the greeting,
and the turn's settings in `**kwargs` (`llm_config_overrides` and the caller's
keywords); pass `**kwargs` on to every model call the greeting makes. A greeting
that offers `tools` to the model and returns its `tool_calls` has them run by
the bot, as a reply from `generate()` does; one that runs its own loop passes
its reply through `tool_runner` or runs the calls itself. A template greeting
ignores both.

### `providers()` and `set_provider()` — Internal LLM Providers

If your strategy creates its own LLM providers (e.g. a separate model for query generation), expose them so DynaBot can register them in the provider catalog:

```python
def providers(self) -> dict[str, Any]:
    return {"query_generation": self._query_provider}

def set_provider(self, role: str, provider: Any) -> bool:
    if role == "query_generation":
        self._query_provider = provider
        return True
    return False
```

### `close()` — Resource Cleanup

Override if your strategy holds resources (connections, providers, background tasks):

```python
async def close(self) -> None:
    if self._query_provider:
        await self._query_provider.close()
```

`close()` fires at bot shutdown and must release resources for **every**
conversation still resident. If your strategy holds *per-conversation*
resources, also override `on_conversation_evicted` (below) so they are freed
as each conversation is reclaimed, rather than accumulating until shutdown.

### `on_conversation_deleted()` — Removing What a Conversation Stored

`DynaBot.clear_conversation()` calls this before it deletes the conversation.
Nothing else does: deleting a conversation from its storage directly skips it.
Override it if your strategy stores anything of a conversation's elsewhere, and
remove it there. The conversation may not be in memory, and an exception stops
the deletion so that it can be tried again. The default does nothing;
`WizardReasoning` removes the conversation's records from memory banks with a
persistent backend.

```python
async def on_conversation_deleted(self, conversation_id: str) -> None:
    await self._notes.delete_for(conversation_id)
```

### `on_conversation_evicted()` — Per-Conversation Cleanup

Override if your strategy holds resources scoped to a single conversation
(e.g. per-conversation database connections). DynaBot fires this hook from its
single conversation-reclamation choke point whenever a conversation's in-memory
state is dropped — LRU eviction (honoring `max_cached_conversations`) or an
explicit `clear_conversation()`. Default: no-op.

```python
def on_conversation_evicted(self, conversation_id: str) -> None:
    state = self._per_conversation.pop(conversation_id, None)
    if state is not None:
        state.close()  # release this conversation's owned resources
```

The call is error-isolated by the bot, so a raised exception is logged and does
not break cache eviction. `WizardReasoning` uses this hook to drop an evicted
conversation's memory banks and close its artifact catalog; strategies without
per-conversation resources inherit the no-op and need no override.

### `undo_to_checkpoint()` — Undoing a Turn

`DynaBot.undo_last_turn()` awaits this once the conversation is back at the node
it undoes to, and saves the conversation afterwards. Override it if a turn changes
anything the conversation's own history does not hold. `checkpoint_node_id` is
`None` for an undo of the first turn of a conversation with no system prompt. The
default does nothing; `WizardReasoning` puts back its memory banks and artifact.

```python
async def undo_to_checkpoint(self, manager, checkpoint_node_id: str | None) -> None:
    await self._notes.undo_to(manager.conversation_id, checkpoint_node_id)
```

### Phased Turn Execution (`PhasedReasoningProtocol`)

By default, DynaBot calls `generate()` as a single opaque call, then runs
its own tool execution loop on any `tool_calls` in the response.  For
strategies that need DynaBot to interleave tool execution *within* the
generation lifecycle (e.g. to update wizard state from tool results before
saving), the `PhasedReasoningProtocol` splits the turn into three phases:

```
DynaBot.chat()
  → strategy.begin_turn(manager, llm, tools, tool_runner=..., **kwargs)
      ← TurnHandle (or early_response for navigation/amendments)
  LOOP:
    → strategy.process_input(handle)
        ← ProcessResult (or early_response for clarification/validation)
    → [DynaBot tool execution — when ProcessResult.needs_tool_execution]
    → if ProcessResult.iterate: loop back to process_input
  → strategy.finalize_turn(handle, tool_results)
      ← LLM response
```

DynaBot detects phased support via `isinstance(strategy,
PhasedReasoningProtocol)` and uses the phased path automatically.
Non-phased strategies continue using the single `generate()` call.

When `process_input` sets `needs_tool_execution=True` and populates
`pending_tool_calls`, DynaBot executes those tools.  The tool calls can
be `ToolCallSpec` objects (wizard config-driven) or LLM `ToolCall` objects
(ReAct LLM-driven) — both share `.name`/`.parameters` attributes.

When `ProcessResult.iterate=True` (ReAct), DynaBot loops back to
`process_input` after tool execution.  When `iterate=False` (wizard
default), DynaBot proceeds directly to `finalize_turn`.  Tool results
(as `list[ToolExecution]`) are passed to `finalize_turn`.

**Built-in implementations:**

- **WizardReasoning** — single iteration (`iterate=False`); tool results
  flow through wizard state via `tool_result_mapping`
- **ReActReasoning** — iterative (`iterate=True`); tool observations are
  added to conversation history; DynaBot loops until the LLM stops
  requesting tools

**When to implement phased execution:**

- Your strategy has complex internal state (like an FSM) that needs to
  reflect tool results before being saved
- You need tool execution to happen at a specific point in the generation
  lifecycle, not after the entire response is produced
- Your strategy has multiple early-return paths (navigation, validation,
  clarification) that should bypass tool execution
- You want per-tool middleware hooks (rate limiting, logging, abort) —
  ReAct uses the phased protocol for this

**When NOT to implement it:**

- Simple strategies that just call `manager.complete()` — use `generate()`
- Most custom strategies — the single `generate()` call is sufficient

**Implementation:**

```python
from dataknobs_bots.reasoning.base import (
    PhasedReasoningProtocol,
    ProcessResult,
    ToolCallSpec,
    TurnHandle,
)


class MyPhasedStrategy(ReasoningStrategy):

    async def begin_turn(self, manager, llm, tools=None, *, tool_runner=None, **kwargs):
        handle = TurnHandle(manager=manager, llm=llm, tools=tools, kwargs=kwargs)
        # Restore state, handle navigation...
        # Set handle.early_response to short-circuit
        return handle

    async def process_input(self, handle):
        result = ProcessResult()
        # Extract data, validate...
        # Set result.early_response for clarification/errors
        # To request tool execution before finalize_turn:
        #   result.pending_tool_calls = [ToolCallSpec(tool_name="...", parameters={...})]
        #   result.needs_tool_execution = True
        return result

    async def finalize_turn(self, handle, tool_results=None):
        # tool_results is a list[ToolExecution] when tools ran, None otherwise
        # Process tool_results, transition state, generate response, save
        return response

    async def generate(self, manager, llm, tools=None, **kwargs):
        """Backward-compatible wrapper."""
        handle = await self.begin_turn(manager, llm, tools, **kwargs)
        if handle.early_response:
            return handle.early_response
        result = await self.process_input(handle)
        if result.early_response:
            return result.early_response
        return await self.finalize_turn(handle)
```

**`tool_runner`.** DynaBot passes every phased strategy's `begin_turn` a
`ToolCallRunner` (`dataknobs_bots.reasoning.base`) as `tool_runner`. It runs
the tool calls in a reply the strategy makes during the turn and does not run
itself: `await tool_runner.run_calls(response, call)` executes them with the
bot's tools and middleware, re-calls the model up to `max_tool_iterations`, and
returns the final response; `tool_runner.stream_calls(chunks, call)` does the
same for a streamed reply. `call` supplies the re-calls' keywords and the tools'
context (`call_kwargs()`, `refresh_prompt()`, `tool_context()`).
`WizardReasoning` uses it for every stage reply; `ReActReasoning` runs its own
calls and ignores it. Name the parameter, as above: a `begin_turn` that only
takes `**kwargs` receives it there, and a strategy that forwards its keywords
to a model call would forward the runner with them.

`WizardReasoning` and `ReActReasoning` are the built-in strategies that
implement the phased protocol.  Subclass `TurnHandle` to carry
strategy-specific state between phases (see `WizardTurnHandle` and
`ReActTurnHandle` for examples).

#### Streaming Phased Execution (`StreamingPhasedProtocol`)

Strategies that implement `StreamingPhasedProtocol` (extends
`PhasedReasoningProtocol`) add `stream_finalize_turn()`, which yields
`LLMStreamResponse` chunks instead of returning a complete response.
`DynaBot.stream_chat()` detects this and streams the finalize phase
token-by-token while keeping `begin_turn` and `process_input` blocking.

```python
from collections.abc import AsyncIterator
from dataknobs_llm import LLMStreamResponse

class MyStreamingPhasedStrategy(ReasoningStrategy):

    # begin_turn and process_input are the same as above

    async def stream_finalize_turn(self, handle, tool_results=None):
        manager = handle.manager
        # Pre-stream work (transitions, state updates)
        # ...
        # Yield streaming chunks
        async for chunk in manager.stream_complete(...):
            yield chunk
        # Post-stream work (save state — only if fully consumed)
```

`WizardReasoning` implements `StreamingPhasedProtocol`.

## Used as a Wizard Stage

A wizard stage can name any registered strategy in its `reasoning:` key
(see [Configuration](configuration.md)). The wizard creates the strategy afresh
for every stage reply, through `from_config`, and calls `generate()` /
`stream_generate()` with:

- **`system_prompt_override`** — the stage prompt: the bot's system prompt
  with the stage's context appended. It carries the stage's goal. Forward it,
  or build on it through `_base_system_prompt()`; a strategy that replaces it
  replies without the stage's goal. `grounded` and `hybrid` build what they
  retrieve onto it.
- **`tools`** — the stage's tools, filtered by its `tools:` list. See
  [Tool calls in a stage reply](#tool-calls-in-a-stage-reply) for who runs
  the calls the model makes. A strategy that never offers them declares
  `ignores_tools`, and a stage listing tools under it is refused.
- **`metadata`** — the wizard snapshot persisted on the reply's node.
- **the turn's settings** — `temperature`, `max_tokens`,
  `llm_config_overrides` and any keywords passed to `chat()`,
  `stream_chat()` or `greet()`.
- **`llm`** — the bot's LLM provider.

The wizard's per-reply runtime objects arrive as keyword arguments to
`from_config`, named in `STAGE_RUNTIME_COMPONENTS`
(`dataknobs_bots.reasoning.base`):

| Component | What it is |
|---|---|
| `prompt_refresher` | Returns the stage prompt rendered from the current wizard state — for a strategy that calls the model more than once and wants a tool's effect on wizard data to show |
| `extra_context` | What the wizard's tools are run with: `banks`, `artifact`, `catalog`, and the `_completion_signal` / `_restart_signal` dicts `complete_wizard` and `restart_wizard` write into. A strategy that runs tools itself passes it to them, or those tools cannot reach the wizard |
| `artifact_registry` | The wizard's artifact registry, if it has one |
| `review_executor` | The wizard's review executor, if it has one |
| `context_builder` | The wizard's context builder, if it has one |

An absent object is not passed. The parent wizard's own shareable
collaborators (`knowledge_base`, `prompt_resolver`, ...) arrive the same way,
and a wizard never forwards one of its own under a runtime-object name
(`WizardReasoning.INTERNAL_COMPONENTS` includes them).

A strategy built on `StructuredConfigConsumer` (`dataknobs_common.structured_config`)
receives them as `self.components`, which is how `ReActReasoning` reads them;
`HybridReasoning` passes them on to its ReAct child. A strategy with its own
`from_config` receives them in its `**kwargs`. Either way `from_config` must
accept keywords it does not use — a `from_config` without `**kwargs` fails
when the wizard creates it, with a hint naming the keys it was given.

### Tool calls in a stage reply

A strategy that passes `tools` on to the model and returns the reply with the
model's `tool_calls`, as `single` and `simple` do, needs no tool handling of its
own: the bot runs the calls inside the stage reply, with its own tool loop,
before the wizard saves its state. The re-calls are made with the stage prompt
rendered afresh and with the turn's settings, and the tools run with
`extra_context`, so `complete_wizard` and `restart_wizard` reach the wizard. The
reply the wizard keeps is the model's final answer. A streamed reply works the
same way: return the calls on the final chunk of `stream_generate()`.

A strategy that runs its calls itself, as `react` and `hybrid` do, declares
`manages_tools` in its `capabilities()`, and the bot then runs none of the calls
its reply carries: any it returns were answered by the strategy or left by its own
cap. It passes `extra_context` to the tools it runs, and re-renders the prompt
between iterations with `prompt_refresher`.

## Registry API

```python
from dataknobs_bots.reasoning import (
    register_strategy,       # Register a strategy class or factory
    list_strategies,         # List all registered strategy names
    get_strategy_factory,    # Get the factory for a strategy name
    is_strategy_registered,  # Check if a name is registered
    get_registry,            # Access the PluginRegistry singleton
)

# Register (raises OperationError if already registered)
register_strategy("my_strategy", MyStrategy)

# Register with override
register_strategy("simple", MyBetterSimple, override=True)

# Factory functions work too
def my_factory(config, **kwargs):
    return MyStrategy(param=config["param"])

register_strategy("my_factory_strategy", my_factory)

# Introspection
list_strategies()         # ['grounded', 'hybrid', 'my_strategy', 'react', ...]
is_strategy_registered("my_strategy")  # True
get_strategy_factory("simple")         # <class 'SimpleReasoning'>
```

## Testing Custom Strategies

Use `BotTestHarness` for end-to-end testing:

```python
import pytest
from dataknobs_bots.reasoning import register_strategy, get_registry
from dataknobs_bots.testing import BotTestHarness
from dataknobs_llm.testing import text_response


@pytest.fixture(autouse=True)
def _register(monkeypatch):
    """Register custom strategy in an isolated registry."""
    import dataknobs_bots.reasoning.registry as reg_module
    from dataknobs_common.registry import PluginRegistry
    from dataknobs_bots.reasoning import ReasoningStrategy
    from dataknobs_bots.reasoning.registry import _register_builtins

    fresh = PluginRegistry[ReasoningStrategy](
        "test_strategies",
        validate_type=ReasoningStrategy,
        canonicalize_keys=True,
        config_key="strategy",
        config_key_default="simple",
        on_first_access=_register_builtins,
    )
    fresh.register("summarize", SummarizeReasoning)
    monkeypatch.setattr(reg_module, "_registry", fresh)


@pytest.mark.asyncio()
async def test_summarize_strategy():
    async with await BotTestHarness.create(
        bot_config={
            "llm": {"provider": "echo", "model": "test"},
            "conversation_storage": {"backend": "memory"},
            "reasoning": {
                "strategy": "summarize",
                "max_summary_tokens": 100,
            },
        },
        main_responses=[text_response("Here is a summary...")],
    ) as harness:
        result = await harness.chat("What happened so far?")
        assert result.response == "Here is a summary..."
```

Use `monkeypatch` to isolate the registry — this prevents test pollution of the global singleton and is safe for parallel test execution.

## Complete Example

```python
"""Custom sentiment-aware reasoning strategy."""

from typing import Any

from dataknobs_bots.reasoning import (
    ReasoningStrategy,
    StrategyCapabilities,
    register_strategy,
)


class SentimentReasoning(ReasoningStrategy):
    """Adjusts system prompt based on detected user sentiment."""

    def __init__(
        self,
        *,
        greeting_template: str | None = None,
        positive_prompt: str = "The user seems happy. Be enthusiastic.",
        negative_prompt: str = "The user seems frustrated. Be empathetic.",
        neutral_prompt: str = "Respond naturally.",
    ) -> None:
        super().__init__(greeting_template=greeting_template)
        self._prompts = {
            "positive": positive_prompt,
            "negative": negative_prompt,
            "neutral": neutral_prompt,
        }

    @classmethod
    def from_config(cls, config: dict[str, Any], **kwargs: Any) -> "SentimentReasoning":
        return cls(
            greeting_template=config.get("greeting_template"),
            positive_prompt=config.get("positive_prompt", "Be enthusiastic."),
            negative_prompt=config.get("negative_prompt", "Be empathetic."),
            neutral_prompt=config.get("neutral_prompt", "Respond naturally."),
        )

    async def generate(
        self,
        manager: Any,
        llm: Any,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        messages = manager.get_messages()
        last_user_msg = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"),
            "",
        )

        # Simple keyword-based sentiment (real implementation would use LLM)
        sentiment = "neutral"
        if any(w in last_user_msg.lower() for w in ("thanks", "great", "love")):
            sentiment = "positive"
        elif any(w in last_user_msg.lower() for w in ("frustrated", "broken", "hate")):
            sentiment = "negative"

        return await manager.complete(
            system_prompt_override=self._prompts[sentiment],
            tools=tools,
            **kwargs,
        )


# Register at application startup
register_strategy("sentiment", SentimentReasoning)
```

```yaml
# config.yaml
llm:
  provider: ollama
  model: llama3.2

reasoning:
  strategy: sentiment
  positive_prompt: "The user is happy! Match their energy."
  negative_prompt: "The user needs support. Be patient and helpful."

conversation_storage:
  backend: memory
```
