# Wizard Advance API

Non-conversational API for advancing wizards without DynaBot, LLM, or ConversationManager infrastructure.

## Overview

`WizardReasoning.advance()` operates the same FSM lifecycle as `generate()` but accepts structured data directly and returns a result object instead of an LLM response. This enables:

- Structured API endpoints for step-by-step data collection
- Custom UIs that manage their own state persistence
- Server-side wizard orchestration without LLM overhead

| Method | Path | Input | Output |
|--------|------|-------|--------|
| `generate()` | Conversational | User message via ConversationManager | LLM response with metadata |
| `advance()` | Non-conversational | Structured `dict` or raw `str` + `WizardState` | `WizardAdvanceResult` |

## Quick Start

```python
from dataknobs_bots.reasoning import WizardReasoning, WizardState
from dataknobs_bots.reasoning import WizardConfigLoader

# Load wizard
loader = WizardConfigLoader()
wizard_fsm = loader.load("wizards/onboarding.yaml")
reasoning = WizardReasoning(wizard_fsm=wizard_fsm)

# Create initial state
state = WizardState(current_stage=reasoning.initial_stage)

# Advance with structured data (dict mode)
result = await reasoning.advance(
    user_input={"name": "Alice"},
    state=state,
)

# Or advance with raw text (extraction mode — requires LLM)
result = await reasoning.advance(
    user_input="My name is Alice",
    state=state,
    llm=provider,
)
if result.missing_fields is not None:
    print(f"Still need: {result.missing_fields}")

print(result.stage_name)    # Next stage name
print(result.stage_prompt)  # Prompt to show user
print(result.completed)     # Whether wizard is done
```

## API Reference

### `WizardReasoning.advance()`

```python
async def advance(
    self,
    user_input: dict[str, Any] | str,
    state: WizardState,
    *,
    navigation: str | None = None,
    llm: Any | None = None,
) -> WizardAdvanceResult:
```

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `user_input` | `dict[str, Any] \| str` | Either a `dict` of pre-extracted structured data (merged directly into `state.data`), or a `str` of raw user text that triggers the extraction pipeline (extract, normalize, merge, defaults, derivations, recovery). |
| `state` | `WizardState` | Current wizard state. Mutated in place and returned in the result. |
| `navigation` | `str \| None` | Optional navigation command: `"back"`, `"skip"`, or `"restart"`. |
| `llm` | `Any \| None` | LLM provider for extraction. Required when `user_input` is a `str` and no `navigation` command is provided. Ignored when `user_input` is a `dict`. |

**Returns:** `WizardAdvanceResult`

**Raises:** `ValueError` if `user_input` is a `str`, `llm` is `None`, and no `navigation` command is provided.

### `WizardAdvanceResult`

| Attribute | Type | Description |
|-----------|------|-------------|
| `state` | `WizardState` | Updated wizard state (caller should persist this). |
| `stage_name` | `str` | Name of the current stage after advance. |
| `stage_prompt` | `str` | Rendered prompt text for the current stage. Jinja2 expressions (e.g. `{{ topic }}`) are resolved with `state.data`. Falls back to raw text on template error. |
| `stage_schema` | `dict \| None` | JSON Schema for the current stage (if any). |
| `suggestions` | `list[str]` | Rendered quick-reply suggestions for the current stage. Jinja2 expressions are resolved per-item; broken items fall back to raw text. |
| `can_skip` | `bool` | Whether the current stage can be skipped. |
| `can_go_back` | `bool` | Whether back navigation is allowed. |
| `completed` | `bool` | Whether the wizard has reached its end state. |
| `transitioned` | `bool` | Whether a stage transition occurred. |
| `from_stage` | `str \| None` | Stage before the advance (None if no transition). |
| `auto_advance_messages` | `list[str]` | Rendered templates from auto-advanced intermediate stages. Empty when no auto-advance occurred. |
| `metadata` | `dict` | Full wizard metadata dict for UI rendering. |
| `extraction` | `Any \| None` | Extraction result when `advance()` ran with raw text input. `None` when `user_input` was a dict. |
| `missing_fields` | `set[str] \| None` | Required fields still missing after extraction. `None` when no extraction was performed. |
| `changed_fields` | `set[str] \| None` | Fields newly set or changed during extraction. `None` when no extraction was performed. |

### `WizardReasoning.initial_stage`

Property returning the name of the wizard's start stage.

### `WizardReasoning.get_wizard_metadata(state)`

Build wizard metadata from state without advancing. Useful for initial page renders or status checks.

### `WizardReasoning.serialize_state(state)`

The stored form of a state: the `fsm_state` a conversational save writes for it, as a dict `json.dumps(..., allow_nan=False)` can write. The state's memory banks, or its artifact, are in it under `banks` / `artifact`. See [State Persistence](#state-persistence).

### `WizardReasoning.ephemeral_keys`

Property returning the keys this wizard never stores: `DEFAULT_EPHEMERAL_KEYS`, `settings.ephemeral_keys` and `settings.per_turn_keys`.

## Navigation

```python
# Go back to previous stage
result = await reasoning.advance({}, state, navigation="back")

# Skip current stage (must be skippable)
result = await reasoning.advance({}, state, navigation="skip")

# Restart wizard from beginning
result = await reasoning.advance({}, state, navigation="restart")
```

## State Persistence

The caller is responsible for persisting `WizardState` between calls. Serialize with `reasoning.serialize_state(state)` and restore with `WizardState.from_dict()`:

```python
import json

# Save
state_dict = reasoning.serialize_state(state)
json_str = json.dumps(state_dict, allow_nan=False)

# Restore
state = WizardState.from_dict(json.loads(json_str))
```

`serialize_state` writes the `fsm_state` a conversational save writes: keys the
wizard never stores are left out (the framework's own, such as `_message` and
`_intent`, plus `settings.ephemeral_keys` and `settings.per_turn_keys`), a value
holding a live object is left out whole, and the rest is written converted (an
`Enum` as its value, a `datetime` as its ISO text, a set as a sorted list, a NaN
as `None`). The same applies to the subflow stack's saved parent data and to each
transition's data snapshot. It does not change `state`, and shares no container
with it. The state's memory banks, or its artifact, are included under `banks` /
`artifact`, which a conversational save stores beside `fsm_state` instead.

`state.to_dict()` applies the same rule, but knows only the framework's ephemeral
keys; `serialize_state(state)` is `state.to_dict(reasoning.ephemeral_keys)`.

### Memory banks and artifacts

Each state carries its own. `advance()` opens the banks the state holds, or new
ones for a state that has none yet, and writes them back before it returns, also
when the call raises. Between calls they are plain data:

```python
state.banks["notes"]["records"]      # a wizard with settings.banks
state.artifact["sections"]["notes"]  # a wizard with settings.artifact
```

`reasoning.banks` shows a state's banks only during the call, to a hook or a
transform. Afterwards read the state.

- The stored state grows with the records in its banks.
- An artifact's fields and sections come from the wizard's config, so a state
  stored before one was added has it, empty, at the next call.
- A bank with a persistent `backend` stores its settings in the state and its
  records in the backend, under an ID that `advance()` puts in
  `state.bank_owner`. The state reads only its own records, unless the bank has
  `scope: shared`. Store the ID with the state (`serialize_state` does): without
  it the records are not found again. A copy of a state has the same ID, so the
  two share their records. Discarding a state leaves its records behind; call
  `await reasoning.discard_state(state)` first to remove them.
- An artifact catalog without a persistent backend is empty at the start of each
  call, since a catalog is not part of the state.
- The connection behind a persistent `backend` stays open between calls, one for
  each event loop. It is closed as its event loop shuts down (each
  `asyncio.run()` call ends its own loop), or by `await reasoning.close()` on
  that loop. Call `close()` when you are done with the wizard.

## Hooks

Lifecycle hooks (`WizardHooks`) fire during `advance()`. The hooks that fire depend on the type of advance:

```python
from dataknobs_bots.reasoning import WizardHooks

hooks = WizardHooks()
hooks.on_exit(lambda stage, data: print(f"Left {stage}"))
hooks.on_enter(lambda stage, data: print(f"Entered {stage}"))
hooks.on_complete(lambda data: print("Wizard complete"))
hooks.on_restart(lambda data: print("Wizard restarted"))

reasoning = WizardReasoning(wizard_fsm=wizard_fsm, hooks=hooks)
```

### Hooks by navigation type

| Hook | Forward | Back | Skip | Restart |
|------|---------|------|------|---------|
| Exit | Yes | No | No | No |
| Enter | Yes (if transitioned) | Yes\* | Yes\* | No |
| Complete | Yes (if end stage) | No | Yes\* (if end stage) | No |
| Auto-advance | Yes (if transitioned) | No | Yes\* | No |
| Subflow pop | Yes (if transitioned) | No | Yes\* | No |
| Restart | No | No | No | Yes |

\* Requires `consistent_navigation_lifecycle=True` (the default).

**Design rationale:**

- **Forward** fires exit before attempting the transition and full post-transition lifecycle (enter, auto-advance, subflow pop) when a transition occurs. No hooks fire when the FSM stays at the same stage.
- **Back** fires only the enter hook — you are returning to a known previous stage, not completing the current one, so exit hooks do not apply. Auto-advance and subflow pop are not run because back navigation targets an explicit history entry.
- **Skip** runs the full post-transition lifecycle (matching forward) because skipping moves forward through the wizard, just without user-provided data.
- **Restart** fires only the restart hook via ``WizardNavigator.restart_cleanup()``. Enter/exit hooks do not fire because restart is a full state reset, not a stage-to-stage transition.

## Navigation Lifecycle Flag

The `consistent_navigation_lifecycle` parameter controls whether back and skip navigation fire lifecycle hooks (marked with \* in the table above).

| Value | Back behavior | Skip behavior |
|-------|--------------|---------------|
| `True` (default) | Fires enter hook on destination stage | Runs full post-transition lifecycle (subflow pop, auto-advance, enter/complete hooks) |
| `False` | No hooks (original behavior) | FSM step only, no lifecycle hooks (original behavior) |

```python
# New behavior (default): back/skip fire lifecycle hooks
reasoning = WizardReasoning(wizard_fsm=wizard_fsm, hooks=hooks)

# Original behavior: back/skip only perform FSM operation
reasoning = WizardReasoning(
    wizard_fsm=wizard_fsm,
    hooks=hooks,
    consistent_navigation_lifecycle=False,
)
```

Via configuration:

```yaml
reasoning:
  strategy: wizard
  wizard_config: wizards/onboarding.yaml
  consistent_navigation_lifecycle: false  # restore original behavior
```

## Example: REST API Endpoint

```python
from fastapi import FastAPI
from dataknobs_bots.reasoning import WizardReasoning, WizardState

app = FastAPI()
reasoning: WizardReasoning  # initialized at startup

@app.post("/wizard/advance")
async def advance_wizard(
    user_input: dict | str,
    state: dict,
    navigation: str | None = None,
):
    wizard_state = WizardState.from_dict(state)

    result = await reasoning.advance(
        user_input=user_input,
        state=wizard_state,
        navigation=navigation,
        llm=provider if isinstance(user_input, str) else None,
    )

    return {
        "stage_name": result.stage_name,
        "stage_prompt": result.stage_prompt,
        "stage_schema": result.stage_schema,
        "suggestions": result.suggestions,
        "can_skip": result.can_skip,
        "can_go_back": result.can_go_back,
        "completed": result.completed,
        "missing_fields": sorted(result.missing_fields) if result.missing_fields is not None else None,
        "changed_fields": sorted(result.changed_fields) if result.changed_fields is not None else None,
        "state": reasoning.serialize_state(result.state),
    }
```

One `WizardReasoning` can step many states at the same time: each call moves
only the `WizardState` it was given, and reads and writes only that state's
memory banks and artifact.

The example hands the whole state to the client and trusts what comes back, so
a client can change anything in it, collected data and bank records included.
Keep the state on the server, or sign it, if that matters to your application.
