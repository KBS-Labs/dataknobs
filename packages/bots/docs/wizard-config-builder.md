# Wizard Config Builder

The `WizardConfigBuilder` provides a fluent, programmatic API for creating wizard configurations. It complements the YAML-based approach by enabling code-driven wizard generation with built-in validation, serialization, and full roundtrip compatibility with `WizardConfigLoader`.

## Overview

| Component | Class | Purpose |
|-----------|-------|---------|
| **Builder** | `WizardConfigBuilder` | Fluent API for constructing wizard configs |
| **Config** | `WizardConfig` | Immutable, validated wizard configuration |
| **Stage** | `StageConfig` | Configuration for a single wizard stage |
| **Transition** | `TransitionConfig` | Configuration for a stage-to-stage transition |
| **Intent Detection** | `IntentDetectionConfig` | Intent detection settings for conversation stages |
| **Context Generation** | `ContextGenerationConfig` | LLM-generated context variable settings |

## Quick Start

### Minimal Wizard

```python
from dataknobs_bots.config import WizardConfigBuilder

wizard = (
    WizardConfigBuilder("onboarding")
    .add_structured_stage("welcome", "What is your name?", is_start=True)
    .add_end_stage("done", "All set!")
    .add_transition("welcome", "done")
    .build()
)

wizard.to_file("configs/wizards/onboarding.yaml")
```

### Conversation-Start Pattern

For the common single-conversation-stage pattern:

```python
from dataknobs_bots.config import WizardConfigBuilder

wizard = (
    WizardConfigBuilder.conversation_start(
        name="assistant",
        prompt="You are a helpful assistant.",
        tools=["knowledge_search", "web_search"],
        tool_reasoning="react",
        max_tool_iterations=5,
    )
    .build()
)
```

### Multi-Stage Wizard

```python
from dataknobs_bots.config import WizardConfigBuilder

wizard = (
    WizardConfigBuilder("survey")
    .set_version("2.0.0")
    .set_description("Customer feedback survey")
    .set_settings(
        tool_reasoning="react",
        max_tool_iterations=3,
        auto_advance_filled_stages=True,
    )
    .add_conversation_stage(
        name="chat",
        prompt="Welcome! Let's collect your feedback.",
        tools=["knowledge_search"],
        is_start=True,
        suggestions=["Tell me about your experience", "I have a complaint"],
        intent_detection={
            "method": "keyword",
            "intents": [
                {"id": "start_survey", "keywords": ["survey", "feedback"]},
            ],
        },
    )
    .add_structured_stage(
        name="rating",
        prompt="How would you rate our service? (1-5)",
        schema={"type": "object", "properties": {"score": {"type": "integer"}}},
        help_text="Enter a number from 1 to 5.",
        suggestions=["1", "2", "3", "4", "5"],
    )
    .add_end_stage("thanks", "Thank you for your feedback!")
    .add_transition("chat", "rating", condition="data.get('_intent') == 'start_survey'")
    .add_transition("rating", "thanks")
    .build()
)
```

## Builder API

### Constructor

```python
WizardConfigBuilder(name: str)
```

Creates a builder with defaults: version `"1.0"`, empty description, no settings.

### Metadata Methods

| Method | Description |
|--------|-------------|
| `set_version(version)` | Set the wizard version string |
| `set_description(description)` | Set a human-readable description |

### Settings

```python
builder.set_settings(
    tool_reasoning="react",
    max_tool_iterations=3,
    auto_advance_filled_stages=True,
    extraction_scope="current_message",
    conflict_strategy="latest_wins",
    extraction_grounding=True,
    extraction_hints={"enum_normalize": True, "normalize_threshold": 0.7},
    timeout_seconds=300,
    scope_escalation={
        "enabled": True,
        "escalation_scope": "wizard_session",
        "recent_messages_count": 3,
    },
)
```

Settings are passed through to the wizard runtime. Common keys include `tool_reasoning` (any registered strategy name or `"single"`), `max_tool_iterations`, `auto_advance_filled_stages`, `extraction_scope`, `conflict_strategy`, `extraction_grounding`, `grounding_overlap_threshold`, `merge_filter`, `extraction_hints`, `timeout_seconds`, `ephemeral_keys`, `store_trace`, `verbose`, and `scope_escalation`.

#### Extraction Scope

The `extraction_scope` setting controls what context the extraction model receives:

- `"wizard_session"` (default): All user messages in the wizard session — comprehensive but heavier.
- `"recent_messages"`: The last N user messages, controlled by `scope_escalation.recent_messages_count` (default 3). A middle ground between session and current message.
- `"current_message"`: Only the user's latest message — fast and focused.

#### Scope Escalation

When `extraction_scope` is `"current_message"`, the extraction model may miss fields that were mentioned in earlier turns. Scope escalation automatically retries with a broader scope when required fields are still missing after the initial extraction:

```python
builder.set_settings(
    extraction_scope="current_message",
    scope_escalation={
        "enabled": True,                     # Default: False
        "escalation_scope": "wizard_session", # Or: "recent_messages"
        "recent_messages_count": 3,           # For recent_messages scope
    },
)
```

Escalation only fires when (a) required fields are missing, (b) the current scope is narrower than the target, and (c) there is prior conversation history to draw on. The grounding filter protects existing data during escalated re-extraction.

The `store_trace` and `verbose` settings propagate to all strategy-backed stages (not just ReAct). Both support per-stage overrides (set directly on the stage dict or via `reasoning_config`) that take precedence over the wizard-level default.

Use `ephemeral_keys` to declare data keys that should not be persisted to storage
(e.g., per-step display data, intermediate computation results):

```python
builder.set_settings(
    ephemeral_keys=["_dedup_result", "_review_summary", "_batch_passed_count"],
)
```

#### Extraction Grounding Settings

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `extraction_grounding` | `bool` | `True` | Enable schema-driven grounding checks. When enabled, extracted values must be grounded in the user's message before they can overwrite existing data. |
| `grounding_overlap_threshold` | `float` | `0.5` | Minimum word-overlap ratio for string grounding (0.0--1.0). |
| `merge_filter` | `str \| None` | `None` | Dotted import path to a custom `MergeFilter` class. Composes with the built-in grounding check (grounding runs first, then the custom filter). |
| `skip_builtin_grounding` | `bool` | `False` | When `True` and a `merge_filter` is set, bypass the built-in grounding check entirely — only the custom filter runs. |
| `extraction_hints` | `dict` | `{}` | Class-level extraction hints. `enum_normalize` (default `true`): normalize extracted enum values to canonical entries. `normalize_threshold` (default `0.7`): fuzzy match threshold. `reject_unmatched` (default `true`): reject enum values that don't match any entry. `boolean_recovery` (default `true`): enable signal-word recovery for boolean fields that extraction fails to fill; only active when `"boolean_recovery"` is in the recovery pipeline. |
| `expansion_config` | `dict \| None` | `None` | Algorithm parameters for value expansion (conjunction sets, phrase-break characters, field-boundary patterns). Uses sensible defaults when absent. Only affects fields with `x-extraction.expand_from_message: true`. |

**Per-field `x-extraction` hints:** Individual schema properties support `x-extraction` annotations for fine-grained control over grounding, normalization, and expansion. Key options include `grounding` (`"exact"` / `"fuzzy"` / `"skip"`), `require_grounded`, `expand_from_message`, `empty_allowed`, and `overlap_threshold`. See [Extraction Grounding](context-aware-wizards.md#extraction-grounding) for the full reference.

See also: [Enum Normalization](context-aware-wizards.md#enum-normalization), [Value Expansion](context-aware-wizards.md#value-expansion).

### Stage Methods

#### `add_conversation_stage()`

Adds a `mode: conversation` stage for free-form chat with optional tool access and intent detection.

```python
builder.add_conversation_stage(
    name="chat",
    prompt="Let's discuss your project.",
    tools=["knowledge_search"],
    is_start=True,
    suggestions=["Tell me more", "What options do I have?"],
    intent_detection={
        "method": "keyword",
        "intents": [
            {"id": "switch_topic", "keywords": ["change", "different"]},
        ],
    },
)
```

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `name` | `str` | Stage identifier |
| `prompt` | `str` | User-facing prompt |
| `tools` | `list[str] \| None` | Available tool names |
| `is_start` | `bool` | Whether this is the start stage |
| `suggestions` | `list[str] \| None` | Quick-reply suggestions |
| `intent_detection` | `dict \| None` | Intent detection config (method + intents) |
| `greeting_template` | `str \| None` | Opening line, rendered once before the stage starts conversing. Takes the opening turn from `response_template`, which is then unreachable — use `clarification_template` for later turns |
| `**kwargs` | `Any` | Additional `StageConfig` fields |

#### `add_structured_stage()`

Adds a data-collection stage with optional JSON Schema validation.

```python
builder.add_structured_stage(
    name="collect_name",
    prompt="What is your full name?",
    schema={"type": "object", "properties": {"name": {"type": "string"}}},
    is_start=True,
    can_skip=True,
    skip_default={"name": "Anonymous"},
    reasoning="react",
    max_iterations=5,
    response_template="Got it, {{ name }}!",
    help_text="Enter your first and last name.",
    context_generation={"variables": {"greeting": "Generate a greeting for {{ name }}"}},
)
```

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `name` | `str` | Stage identifier |
| `prompt` | `str` | User-facing prompt |
| `schema` | `dict \| None` | JSON Schema for input validation |
| `tools` | `list[str] \| None` | Available tool names |
| `is_start` | `bool` | Whether this is the start stage |
| `is_end` | `bool` | Whether this is an end stage |
| `can_skip` | `bool` | Whether the user can skip |
| `skip_default` | `dict[str, Any] \| None` | Values written into the collected data when skipped, as `{key: value}` |
| `skip_default_mode` | `str \| None` | `"fill"` (write only where the key is unset — `null` counts as unset) or `"overwrite"` (the default) |
| `suggestions` | `list[str] \| None` | Quick-reply suggestions |
| `greeting_template` | `str \| None` | Opening line, rendered once when the stage first speaks and not repeated |
| `response_template` | `str \| None` | Template-driven response (bypasses LLM), re-rendered every turn on a structured stage |
| `help_text` | `str \| None` | Help message |
| `reasoning` | `str \| None` | Strategy name: `"single"`, `"react"`, `"grounded"`, or any registered strategy |
| `reasoning_config` | `dict \| None` | Strategy-specific config (forwarded to `from_config()`) |
| `max_iterations` | `int \| None` | Max iterations for ReAct reasoning |
| `context_generation` | `dict \| None` | LLM context generation config |
| `**kwargs` | `Any` | Additional `StageConfig` fields |

#### `add_end_stage()`

Adds a terminal stage (sets `is_end=True` automatically).

```python
builder.add_end_stage("done", "Thank you! Your session is complete.")
```

#### `add_stage()`

Adds a pre-built `StageConfig` directly for advanced use cases.

```python
from dataknobs_bots.config import StageConfig

stage = StageConfig(
    name="custom",
    prompt="Custom stage with full control.",
    is_start=True,
    llm_assist=True,
    llm_assist_prompt="Help the user with their query.",
)
builder.add_stage(stage)
```

### Transitions

```python
builder.add_transition(
    from_stage="chat",
    to_stage="quiz",
    condition="data.get('_intent') == 'quiz'",
    transform="transform_chat_to_quiz",
    priority=10,
    derive={"quiz_topic": {"from_field": "selected_topic"}},
    metadata={"description": "User wants to start a quiz"},
)
```

Transitions are stored separately and attached to their source stage at build time. This means stages and transitions can be added in any order.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `from_stage` | `str` | Source stage name |
| `to_stage` | `str` | Target stage name |
| `condition` | `str \| None` | Python expression evaluated with `data` in scope |
| `transform` | `str \| list[str] \| None` | Transform function name(s) |
| `priority` | `int \| None` | Evaluation priority, lowest first — see [Transition order](#transition-order) |
| `derive` | `dict \| None` | Data derivation rules |
| `metadata` | `dict \| None` | Custom metadata copied onto the compiled arc — see [Naming an arc](#naming-an-arc) |

#### Transition order

When more than one transition's condition holds, the wizard takes the one with
the **lowest** `priority`. A transition without a priority counts as its position
in the stage's list, starting from 0, so a stage that sets none takes the first
one written. Equal priorities keep the written order too.

The same rule picks between subflow transitions. A subflow transition whose
condition holds is pushed before the stage's other transitions are considered,
whatever their priority.

An FSM arc's `priority` runs the other way: the highest is taken first. The
wizard loader converts the number, so write wizard priorities lowest first.

### Intent Detection

Intent detection can be configured inline on conversation stages or added separately:

```python
# Method 1: Inline (via add_conversation_stage)
builder.add_conversation_stage(
    name="chat",
    prompt="...",
    intent_detection={
        "method": "keyword",
        "intents": [{"id": "quiz", "keywords": ["quiz", "test"]}],
    },
)

# Method 2: Separate (via add_intent_detection)
builder.add_intent_detection(
    stage="chat",
    method="llm",
    intents=[{"id": "quiz", "description": "User wants to take a quiz"}],
)
```

### Global Tasks

```python
builder.add_global_task(
    task_id="collect_name",
    description="Get the user's name",
    required=True,
    completed_by="field",
    field_name="user_name",
)

builder.add_global_task(
    task_id="search_kb",
    description="Search the knowledge base",
    required=False,
    depends_on=["collect_name"],
    completed_by="tool",
    tool_name="knowledge_search",
)
```

## Validation

The builder validates the configuration at build time and provides both errors and warnings.

### Errors (block build)

| Condition | Error |
|-----------|-------|
| No stages | "Wizard must have at least one stage" |
| No start stage | "Wizard must have exactly one start stage" |
| Multiple start stages | "Wizard has multiple start stages: [...]" |
| Duplicate stage names | "Duplicate stage name: '...'" |
| Transition to unknown stage | "Stage '...' has transition to unknown stage '...'" |
| Transition from unknown stage | "Transition from unknown stage '...' to '...'" |
| Intent detection on unknown stage | "Intent detection references unknown stage '...'" |
| Invalid reasoning value | "Stage '...' has invalid reasoning value '...'" |
| Invalid mode value | "Stage '...' has invalid mode value '...'" |

### Warnings (logged, don't block build)

| Condition | Warning |
|-----------|---------|
| `max_iterations` without `reasoning` | "Stage '...' sets max_iterations but has no reasoning mode" |
| End stage with transitions | "End stage '...' has transitions that will never be followed" |
| Unreachable stages | "Stage '...' is not reachable from the start stage" |

### Pre-Build Validation

Use `validate()` to check without building:

```python
result = builder.validate()
if not result.valid:
    for error in result.errors:
        print(f"Error: {error}")
for warning in result.warnings:
    print(f"Warning: {warning}")
```

## Serialization

### To Dict

```python
config = builder.build()
config_dict = config.to_dict()
# config_dict is compatible with WizardConfigLoader.load_from_dict()
```

### To YAML

```python
yaml_str = config.to_yaml()
```

### To File

```python
config.to_file("configs/wizards/my-wizard.yaml")
# Creates parent directories if they don't exist
```

## Roundtrip

Existing wizard YAML files can be loaded into a builder, modified, and re-exported:

```python
# Load from file
builder = WizardConfigBuilder.from_file("configs/wizards/existing.yaml")

# Modify
builder.add_structured_stage("new_stage", "New question?")
builder.add_transition("existing_stage", "new_stage")

# Rebuild
wizard = builder.build()
wizard.to_file("configs/wizards/updated.yaml")
```

Or from a dict:

```python
builder = WizardConfigBuilder.from_dict(existing_config_dict)
```

## Integration with DynaBotConfigBuilder

Use `set_reasoning_wizard()` on `DynaBotConfigBuilder` to combine bot and wizard configs:

```python
from dataknobs_bots.config import DynaBotConfigBuilder, WizardConfigBuilder

# Build the wizard config
wizard = (
    WizardConfigBuilder("assistant")
    .add_conversation_stage("chat", "How can I help?", is_start=True)
    .build()
)

# Write it to disk
wizard.to_file("configs/wizards/assistant.yaml")

# Reference it from the bot config
bot_config = (
    DynaBotConfigBuilder()
    .set_llm("ollama", model="llama3.2")
    .set_conversation_storage("memory")
    .set_reasoning_wizard(wizard)  # Uses wizard.name as the config path
    .build()
)
```

You can also pass a file path string directly:

```python
bot_config = (
    DynaBotConfigBuilder()
    .set_llm("ollama", model="llama3.2")
    .set_conversation_storage("memory")
    .set_reasoning_wizard("configs/wizards/assistant.yaml")
    .build()
)
```

## StageConfig Reference

All fields available on `StageConfig`:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `name` | `str` | (required) | Stage identifier |
| `prompt` | `str` | (required) | User-facing prompt |
| `is_start` | `bool` | `False` | Whether this is the start stage |
| `is_end` | `bool` | `False` | Whether this is an end stage |
| `can_skip` | `bool` | `False` | Whether the user can skip this stage |
| `skip_default` | `dict[str, Any] \| None` | `None` | Values written into the collected data when the stage is skipped |
| `skip_default_mode` | `str \| None` | `None` | Block-level mode for those values: `"fill"` or `"overwrite"` (the default). See [Skip Defaults](configuration.md#skip-defaults) |
| `can_go_back` | `bool` | `True` | Whether the user can go back |
| `auto_advance` | `bool \| None` | `None` | Auto-advance past this stage. `true` overrides global to enable, `false` overrides global to disable, absent/`None` defers to `auto_advance_filled_stages`. See [Message Stages](context-aware-wizards.md#message-stages) |
| `confirm_first_render` | `bool` | `True` | Whether to pause for confirmation on first render. Set to `false` to skip and evaluate transitions immediately |
| `confirm_on_new_data` | `bool` | `False` | Re-render confirmation when schema values change |
| `label` | `str \| None` | `None` | Display label |
| `suggestions` | `tuple[str, ...]` | `()` | Quick-reply suggestions |
| `help_text` | `str \| None` | `None` | Help message |
| `schema` | `dict \| None` | `None` | JSON Schema for validation |
| `transitions` | `tuple[TransitionConfig, ...]` | `()` | Stage transitions |
| `tools` | `tuple[str, ...]` | `()` | Available tool names |
| `reasoning` | `str \| None` | `None` | Strategy name: `"single"`, `"react"`, `"grounded"`, or any registered name |
| `reasoning_config` | `dict[str, Any] \| None` | `None` | Strategy-specific config (forwarded to `from_config()`) |
| `max_iterations` | `int \| None` | `None` | Max ReAct iterations |
| `extraction_model` | `str \| None` | `None` | Model for extraction |
| `greeting_template` | `str \| None` | `None` | Opening line, rendered once when the stage first speaks |
| `response_template` | `str \| None` | `None` | Template-driven response |
| `clarification_template` | `str \| None` | `None` | Rendered on a `mode: conversation` stage's later turns in place of the LLM |
| `confirmation_template` | `str \| None` | `None` | Jinja2 template for confirmation. Overrides auto-generated confirmation |
| `llm_assist` | `bool` | `False` | Enable LLM-assisted responses |
| `llm_assist_prompt` | `str \| None` | `None` | Custom LLM assist prompt |
| `context_generation` | `ContextGenerationConfig \| None` | `None` | LLM context generation |
| `mode` | `str \| None` | `None` | `"conversation"` for chat stages |
| `intent_detection` | `IntentDetectionConfig \| None` | `None` | Intent detection settings |
| `tasks` | `tuple[dict, ...]` | `()` | Stage-level tasks |
| `capture_mode` | `str \| None` | `None` | Extraction control: `"auto"`, `"verbatim"`, or `"extract"` |
| `re_extract_on_entry` | `bool \| str \| None` | `None` | Re-extract from the triggering message when entering via transition. `true` extracts and relaxes auto-advance gates; `"capture_only"` extracts but keeps gates enforced. See [Transition Re-Extraction](context-aware-wizards.md#transition-re-extraction) |
| `tool_result_mapping` | `tuple[dict, ...]` | `()` | Post-extraction tool calls with result-to-state mapping (see below) |

### Tool Result Mapping

The `tool_result_mapping` field enables config-driven tool execution after extraction. When a stage has `tool_result_mapping` and extraction succeeds, DynaBot automatically executes the specified tools and maps their results into wizard state — without an LLM call.

```yaml
stages:
  - name: lookup
    schema:
      properties:
        product_name: { type: string }
    tool_result_mapping:
      - tool: product_lookup           # tool name in registry
        params:                         # tool_param → state_key
          query: "product_name"
        mapping:                        # result_key → state_key
          product_id: "product_id"
          category: "product_category"
        on_error: skip                  # skip (default) | fail
    transitions:
      - target: review
        condition: "has('product_id')"
```

| Field | Type | Description |
|-------|------|-------------|
| `tool` | `str` | Tool name in the registry |
| `params` | `dict[str, str]` | Tool parameter name → wizard state key. Missing state keys are omitted (not passed). |
| `mapping` | `dict[str, str]` | Tool result key → wizard state key. For dict results, maps matching keys. For non-dict results, maps to the first target key. |
| `on_error` | `str` | `"skip"` (default): silently skip mapping. `"fail"`: write `_tool_error_{tool_name}` to state. |

Key points:
- **Flat key mapping only** — no JSONPath or nested access
- **Tool wins** — tool results overwrite extracted data
- **No conversation observations** — results flow through state, not chat history
- **No result chaining** — one tool's output cannot feed another in the same turn
- **`confirm_first_render` interaction** — on stages with a `response_template`, extraction triggers a confirmation early-return on the first turn. Tools fire on the *subsequent* turn (when the user confirms), not the extraction turn. Transition conditions that check tool-populated keys therefore require two round-trips. Set `confirm_first_render: false` to skip confirmation and let tools + transitions fire on the extraction turn.

## TransitionConfig Reference

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `target` | `str` | (required) | Target stage name |
| `condition` | `str \| None` | `None` | Python expression with `data` in scope |
| `transform` | `str \| list[str] \| None` | `None` | Transform function name(s) |
| `priority` | `int \| None` | `None` | Evaluation priority, lowest first — see [Transition order](#transition-order) |
| `derive` | `dict \| None` | `None` | Data derivation rules |
| `metadata` | `dict \| None` | `None` | Custom metadata copied onto the compiled arc. A `name` key names the arc explicitly — see [Naming an arc](#naming-an-arc) |
| `subflow` | `dict \| None` | `None` | Subflow configuration |

### Naming an arc

A stage may declare several transitions to the *same* target — different
conditions, one destination. The compiled FSM arc carries a name so that
downstream readers can tell them apart: it is what the step reports as
`StepResult.transition`, what the wizard's DEBUG step log names, and what
a `TransitionRecord` persists as `transition_name`.

Unless you name it yourself, the name is derived as
`"<source>-><target>#<index>"`, where the index is the transition's
position in its stage's `transitions` list. That extends the FSM's own
`"<source>-><target>"` form for an unnamed arc, so the prefix stays
greppable and only the discriminator is new.

To name one explicitly, put a `name` in the transition's `metadata`:

```yaml
transitions:
  - target: done
    condition: "data.get('route') == 'fast'"
    metadata:
      name: fast_path
  - target: done
    condition: "data.get('route') == 'slow'"
```

```python
builder.add_transition(
    "gather", "done",
    condition="data.get('route') == 'fast'",
    metadata={"name": "fast_path"},
)
```

An explicit name wins over the derived one, and applies to both the arc
and the stage metadata that describes it, so the two cannot disagree.

**Keep explicit names unique within a stage.** The name is the only
discriminator between sibling arcs, so two transitions answering to one
string are exactly as unidentifiable as two anonymous ones — the step
log, a record's `condition_evaluated` and `transition_name`, and the
FSM's own `arc_name` selector all resolve an arc by this string. The
loader warns at load time when two transitions in a stage compile to the
same name, and the readers record nothing rather than naming whichever
came first. The derived form carries the index and cannot collide.

The derived index is a **position, not an identity**: reorder a stage's
transitions, or insert one above an existing one, and the same route
compiles to a different name from then on. Records written earlier keep
the name they were written with — each carries its own
`condition_evaluated`, so it stays internally consistent, but
correlating an old name against the current config does not survive the
edit. An explicit `name` is how you get one that does.
