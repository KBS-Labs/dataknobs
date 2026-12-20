# Wizard Subflows

Reusable, nestable wizard flows that can be invoked from within a parent wizard.

## Table of Contents

- [Overview](#overview)
  - [First-Render Confirmation in Subflow Stages](#first-render-confirmation-in-subflow-stages)
  - [What the End Stage Says](#what-the-end-stage-says)
- [Configuration](#configuration)
  - [Transition Syntax](#transition-syntax)
  - [Subflow Block Fields](#subflow-block-fields)
  - [Which Subflow Config Is Live Inside a Push](#which-subflow-config-is-live-inside-a-push)
  - [When the Guard Is Evaluated, and What It Can See](#when-the-guard-is-evaluated-and-what-it-can-see)
  - [Navigation Inside a Pushed Subflow](#navigation-inside-a-pushed-subflow)
- [Data Flow](#data-flow)
  - [data_mapping (Parent to Child)](#data_mapping-parent-to-child)
  - [result_mapping (Child to Parent)](#result_mapping-child-to-parent)
- [SubflowContext](#subflowcontext)
- [Subflow Definitions](#subflow-definitions)
  - [Inline Definitions](#inline-definitions)
  - [File-Based Definitions](#file-based-definitions)
- [Nested Subflows](#nested-subflows)
- [Example: Knowledge Base Acquisition Subflow](#example-knowledge-base-acquisition-subflow)

---

## Overview

Subflows allow a wizard to delegate a portion of its conversation to an independent wizard network and then resume where it left off. This is useful when:

- A multi-step data collection sequence is shared across several wizards (e.g., collecting user credentials, gathering document metadata).
- A wizard stage needs to branch into a detailed sub-conversation that has its own stages, validation, and transitions.
- You want to keep wizard configurations modular and maintainable.

When a subflow is triggered, the parent wizard's state is saved onto a stack, the subflow wizard takes over, and once the subflow reaches its end stage, control returns to the parent with results mapped back into the parent's data.

Because the state is maintained on a stack (`WizardState.subflow_stack`), subflows can be nested -- a subflow can itself push another subflow.

### First-Render Confirmation in Subflow Stages

Subflow stages follow the same first-render confirmation behavior as main flow stages: when a stage has a `response_template` and receives new extracted data on its first visit, the wizard shows a confirmation summary and returns **before evaluating transitions**. The next user message triggers transition evaluation.

By default, the confirmation is auto-generated from the stage's schema field descriptions and extracted values. To customize the confirmation message, set `confirmation_template` — a Jinja2 template with the same context as `response_template`:

```yaml
stages:
  - name: team_lead
    response_template: "Who is the team lead?"
    confirmation_template: "Lead: {{ lead_name }}. Correct?"
    schema:
      type: object
      properties:
        lead_name: { type: string, description: Team lead name }
```

This means each subflow stage that collects data via a schema adds one confirmation turn to the conversation. Plan for this when estimating turn counts:

```
[parent] User provides data → subflow pushes → lands on subflow start stage
[subflow] Bot shows confirmation (auto-generated or confirmation_template)  ← Turn N
[subflow] User confirms → extraction → transition fires → pop              ← Turn N+1
[parent] Bot renders return stage template
```

Stages with `reasoning: react` skip this confirmation and evaluate transitions immediately. To skip the confirmation on non-ReAct stages, set `confirm_first_render: false` on the stage:

```yaml
stages:
  - name: configure_quiz
    confirm_first_render: false    # Skip confirmation, evaluate transitions immediately
    response_template: |
      Quiz settings: {{ quiz_question_count }} questions
    schema:
      type: object
      properties:
        quiz_question_count: { type: integer }
      required: [quiz_question_count]
    transitions:
      - target: quiz_complete
        condition: "data.get('quiz_question_count')"
```

Alternatively, omit the `response_template` entirely (let the LLM generate the response instead).

### What the End Stage Says

A subflow's `is_end` stage is entered and left inside a single turn: reaching it satisfies `SubflowManager.should_pop()`, so the pop runs in the same step that landed there and the parent resumes at its `return_stage`. The end stage still gets to speak. Its `response_template` renders **before** the pop -- against the subflow's own data, under the subflow's own stage name -- and the message is prepended to the turn ahead of whatever the parent's return stage renders.

```yaml
# In a subflow definition
  - name: saved
    is_end: true
    response_template: "Indexed {{ document_count }} documents."

  - name: nothing_saved
    is_end: true
    response_template: "Nothing was saved: {{ source }} could not be read."
```

A user completing that subflow sees the end stage's line, then the parent's. This is what makes a subflow's *failing* exit usable: a branch whose only job is to explain that nothing was built has nowhere else to say it.

Three consequences follow from the stage being left as soon as it is reached:

- The template renders against the subflow's data, which the pop then replaces with the parent's. A value that exists only inside the subflow -- `document_count` above -- is interpolated correctly here and is gone by the time the parent renders. Fields the parent needs must still travel through [`result_mapping`](#result_mapping-child-to-parent).
- **`prompt` is not one of the templates the pop can render.** The departing stage offers `greeting_template`, `response_template`, or `clarification_template` and nothing else, so an end stage carrying only a `prompt` is still silent. (`prompt` *is* rendered elsewhere -- into the turn's `stage_prompt` metadata -- and is handed to the model verbatim as the stage's goal. It is simply not a candidate here.) A completion message goes in `response_template`.
- `auto_advance: true` on an end stage does nothing. The auto-advance loop excludes end stages by design; a flow that has ended has nothing to advance to. Set the template, not the flag.

## Configuration

### Transition Syntax

A subflow is triggered by a transition whose `target` is the sentinel value `"_subflow"` (defined as `SUBFLOW_TARGET` in `wizard_loader.py`). The transition includes a `subflow:` block that specifies which subflow network to invoke and how data flows between parent and child.

```yaml
stages:
  - name: collect_info
    prompt: "Let me gather some details about your knowledge base."
    transitions:
      - target: "_subflow"
        condition: "data.get('needs_kb_details')"
        subflow:
          network: kb_acquisition
          return_stage: review
          data_mapping:
            project_name: kb_name
            user_id: owner_id
          result_mapping:
            kb_url: knowledge_base_url
            kb_status: ingestion_status
```

When the condition evaluates to true, the wizard pushes the `kb_acquisition` subflow. Once the subflow completes, the parent resumes at the `review` stage with the mapped results.

### Subflow Block Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `network` | `str` | Yes | Name of the subflow network to load |
| `return_stage` | `str` | No | Stage to transition to when the subflow completes. Defaults to the stage that pushed the subflow. |
| `data_mapping` | `dict[str, str]` | No | Maps parent field names to subflow field names (parent -> child). |
| `result_mapping` | `dict[str, str]` | No | Maps subflow field names back to parent field names (child -> parent). |

### Which Subflow Config Is Live Inside a Push

A pushed subflow keeps its own FSM, and every read of the stage in play goes
to whichever FSM owns that stage. So **everything a subflow declares at the
stage level means the same thing inside a push as it does when the same file
is loaded as a wizard of its own.** The fields travel with the stage; there is
no separate subflow-flavoured path reading them.

**A subflow's wizard-level `settings:` block is the exception, and it is
inert.** Settings are read once, off the top-level flow, when the strategy is
built — the extractor is constructed with that flow's `extraction_scope`, the
navigator with that flow's `navigation` block — and those collaborators outlive
every push and pop. Nothing re-reads `settings` from the flow a push made
active, so a subflow declaring `extraction_scope: current_message` runs under
whatever the parent declared, *including while its own stage is current*. The
block is parsed and stored on the subflow's FSM; it is simply never consulted.

| Level | Live inside a push? | Why |
|---|---|---|
| **Stage** — `prompt`, `schema`, `response_template`, `collection_mode`, `extraction_scope`, `auto_advance`, `can_skip`, `skip_default`, `navigation`, and the rest | ✅ | read from the FSM that owns the stage |
| **Transition** — a subflow guard's `condition` | ✅ | see [When the Guard Is Evaluated](#when-the-guard-is-evaluated-and-what-it-can-see) |
| **Wizard** — every key of `settings:` | ❌ | hoisted once off the top-level flow; **reported at load** |

`navigation` is the one word that appears at both levels, and the levels
disagree. A subflow **stage** carrying its own `navigation:` block is live, as
[Navigation Inside a Pushed Subflow](#navigation-inside-a-pushed-subflow)
describes. The same block written under a subflow's `settings:` is not.

**Say it per stage instead.** Two of the settings have stage-level
counterparts that *are* read from the active flow — `extraction_scope` and
`auto_advance` — and a stage's own `extraction_scope` is preferred over the
hoisted wizard-level one:

```yaml
# In a subflow definition. Live, because it is on the stage.
stages:
  - name: gather
    extraction_scope: current_message
```

The loader does not leave this to be discovered at runtime: loading a subflow
that declares `settings:` logs a warning naming the keys it found. It is a
warning and not a refusal, because the block is not *wrong* — the same file
loaded directly as a wizard honours every key of it. It is unread only here.

One nearby field is inert for a reason that has nothing to do with subflows.
`auto_advance: true` on an `is_end` stage does nothing whether the stage is in
a subflow or not, because end stages are excluded from the auto-advance loop;
see [What the End Stage Says](#what-the-end-stage-says). It is reported at load
too, and for that reason the report is not limited to subflows.

### When the Guard Is Evaluated, and What It Can See

The `condition` on a subflow transition — the **guard** — is evaluated at
one fixed point in the turn: after the stage's pre-transition preparation
and before the FSM step. Both halves of that matter, and neither is
arbitrary.

**After the preparation** means a guard reads the same state an ordinary
transition condition reads. Everything below is visible to a guard on the
turn it is written:

| Written by | Visible to the guard |
|---|---|
| Extraction (`schema:` fields merged from the user's message) | ✅ |
| Tool execution and `tool_result_mapping:` | ✅ |
| A transition's `derive:` block | ✅ |
| The stage's `routing_transforms:` | ✅ |

The last two are the ones worth naming, because they run *as part of* the
transition decision rather than before it. A guard reading a key its own
stage's routing transform computes fires on that turn.

**Before the FSM step** means a push pre-empts an ordinary transition
declared on the same stage. A subflow transition compiles to a *self-loop*
arc — its FSM target is the stage it came from — so the FSM cannot perform
the push, and if the guard were asked afterwards an unconditional sibling
transition would have consumed the turn first.

Two consequences follow from the self-loop shape and are worth knowing
when reading logs:

- The FSM evaluates the guard's condition string **a second time**, on its
  own arc, after the push decision was already taken. That evaluation
  moves the FSM from the stage to itself and nothing acts on its result.
  A `WizardFSM` DEBUG line reporting that the FSM *stayed* at a stage with
  subflow transitions is describing this, not a failed condition.
- A guard that declines is logged by `SubflowManager` at DEBUG, naming the
  conditions that were asked and said no. Without it, a decline looks
  exactly like a stage with no subflow transition at all.

Both `chat()`/`stream_chat()` and the non-conversational `advance()` run
this same sequence, so a subflow is pushed at the same point on either
path. Before this was shared, `advance()` had no guard at all and could
be carried *out* of a subflow it had no way to enter.

### Navigation Inside a Pushed Subflow

**A stage config means the same thing wherever the stage is reached.** The
navigation commands — back, skip, restart — resolve against the FSM that
actually owns the current stage, which inside a push is the subflow's. So
a subflow stage's `can_skip:` and its own `navigation:` block work exactly
as they do when the same stage heads a wizard of its own:

```yaml
# In a subflow definition. Both fields are live once the subflow is pushed.
stages:
  - name: define_method
    can_skip: true
    navigation:
      skip:
        keywords: ["done", "that's it", "finished"]
```

Two things follow, and the second is the one to check an existing config
against:

- **Stage-level keywords replace the wizard-level ones**, per command, as
  they always have outside a subflow. The stage above answers to `done`,
  `that's it` and `finished` — and *not* to the default `skip`, because
  it declared a `skip:` block and that block is the whole list. Keep
  `skip` in the list if you want both.
- **Restart leaves the subflow.** `restart` / `start over` returns the
  user to the **main** flow's start stage and unwinds the subflow stack
  with it; it is not a way to restart the subflow in place. The unwind is
  recorded — one `subflow_pop` transition per frame torn down — so the
  audit trail pairs with the `subflow_push` that opened it. Restart also
  clears task completion, so a restarted wizard starts its checklist
  empty.

#### Amendment jumps across a frame boundary

Amendment jumps (`allow_post_completion_edits`) resolve a section name
against the **whole** flow — the main stages and every subflow's — so a
section may name a stage in either frame. Two consequences worth knowing:

- A jump whose target is in the main flow while a subflow is open
  **unwinds the subflow first**, exactly as restart does. There is no
  way to be on a main-flow stage with a subflow still loaded.
- A jump naming a stage inside some *other*, inactive subflow is
  **declined** and logged. Entering a subflow needs a parent stage to
  return to and a data mapping to apply, and an amendment supplies
  neither; the wizard stays where it is.

A custom `section_to_stage_mapping` is returned before this check, as it
always has been — naming a stage explicitly is taken at face value.

A subflow stage's `navigation:` block is read through the same
implementation as the wizard-level one, and its fields are type-checked
the same way — `keywords` must be a **list** of strings, and a bare
string is iterated into one keyword per character. The full contract is
under **Navigation Commands** in the configuration guide.
<!-- Named rather than linked: this page is transcluded into the docs
     site verbatim, so a relative .md link resolves in one tree and not
     the other. That is why this file carries no cross-doc links. --> The reason it is worth repeating here is that a subflow stage
is the position where it went unnoticed: before this fix the block was
never read at all inside a push, so a wrong-typed one was inert rather
than wrong.

Before this was resolved against the active FSM, all of the above read
from the main FSM — which does not have the subflow's stages. Asking it
returns an empty metadata dict, and an empty dict is indistinguishable
from a stage that declared nothing: `can_skip` read as `false`, a stage's
own keywords read as absent, and the stage a back command landed on
rendered with no prompt, schema or template. A subflow stage that
declared both fields got neither, silently, and a config that was correct
standalone became a dead end when pushed.

## Data Flow

Data mapping is directional and explicit. Only the fields you list in the mapping dictionaries are transferred; the rest stay isolated between parent and child.

### data_mapping (Parent to Child)

When a subflow is pushed, `data_mapping` controls which fields from the parent's `wizard_state.data` are copied into the subflow's initial data. The keys are parent field names; the values are the field names they become in the subflow.

```yaml
data_mapping:
  project_name: kb_name      # parent's "project_name" -> subflow's "kb_name"
  user_id: owner_id           # parent's "user_id" -> subflow's "owner_id"
```

Internally, `_apply_data_mapping()` (in `wizard_subflows.py`) iterates the mapping and copies each matched field:

```python
def _apply_data_mapping(
    source_data: dict[str, Any],
    mapping: dict[str, str],
) -> dict[str, Any]:
    if not mapping:
        return {}
    result: dict[str, Any] = {}
    for parent_field, subflow_field in mapping.items():
        if parent_field in source_data:
            result[subflow_field] = source_data[parent_field]
    return result
```

If `data_mapping` is empty or omitted, the subflow starts with an empty data dict.

### result_mapping (Child to Parent)

When a subflow reaches its end stage and is popped, `result_mapping` controls which fields from the subflow's data are merged back into the parent's data. The keys are subflow field names; the values are the parent field names they map to.

```yaml
result_mapping:
  kb_url: knowledge_base_url  # subflow's "kb_url" -> parent's "knowledge_base_url"
  kb_status: ingestion_status # subflow's "kb_status" -> parent's "ingestion_status"
```

The parent's original data (captured at push time in `SubflowContext.parent_data`) is restored first, then the mapped results are merged on top via `dict.update()`. This means the subflow cannot accidentally overwrite parent fields that are not listed in `result_mapping`.

```python
# In SubflowManager.handle_pop:
parent_data = dict(subflow_context.parent_data)
result_data = _apply_result_mapping(
    wizard_state.data, subflow_context.result_mapping
)
parent_data.update(result_data)
...
wizard_state.replace_data(parent_data)
```

Note the last line: a push and a pop both replace the collected data
through `WizardState.replace_data()`, which empties and refills the
existing dict rather than assigning a new one to `wizard_state.data`. The
dict is handed out by reference -- a wizard turn publishes it so a
`ContextAwareTool` can read and write live wizard state -- so rebinding it
mid-turn would leave a tool operating on the flow the turn started in.
Hold `wizard_state.data` across a flow change and it stays the right dict.

## SubflowContext

When a subflow is pushed, a `SubflowContext` dataclass is created and appended to `WizardState.subflow_stack`. This captures everything needed to restore the parent's state when the subflow completes.

```python
@dataclass
class SubflowContext:
    parent_stage: str              # Stage in parent flow before push
    parent_data: dict[str, Any]    # Copy of wizard data at push time
    parent_history: list[str]      # Copy of stage history at push time
    return_stage: str              # Stage to transition to on pop
    result_mapping: dict[str, str] # Subflow field -> parent field mapping
    subflow_network: str           # Name of the subflow network
    push_timestamp: float          # When the subflow was pushed (time.time())
```

`SubflowContext` supports serialization via `to_dict()` and `from_dict()`, so the full subflow stack can be persisted and restored across conversation turns. `parent_data` is stored by the rule the wizard's own data is stored by: ephemeral keys are left out, so a subflow that returns after a restore does not bring back a `_message` or `_intent` from the turn it was pushed.

`WizardState` exposes three convenience properties for inspecting subflow status:

| Property | Return Type | Description |
|----------|-------------|-------------|
| `is_in_subflow` | `bool` | `True` if `subflow_stack` is not empty |
| `subflow_depth` | `int` | Number of subflows on the stack (0 = main flow) |
| `current_subflow` | `SubflowContext \| None` | Top of the stack, or `None` if in main flow |

## Subflow Definitions

Subflows are self-contained wizard configurations. They have their own `stages`, `transitions`, start stage, and end stage. The `WizardConfigLoader` supports three locations for subflow definitions.

### Inline Definitions

Define the subflow directly in the parent wizard config under a top-level `subflows:` key:

```yaml
name: onboarding-wizard
version: "1.0"

stages:
  - name: welcome
    is_start: true
    prompt: "Welcome! Let's set up your project."
    transitions:
      - target: "_subflow"
        condition: "data.get('intent') == 'import'"
        subflow:
          network: kb_acquisition
          return_stage: review
          result_mapping:
            collected_url: kb_url

  - name: review
    prompt: "Great, your KB is at {{ kb_url }}. Ready to continue?"
    transitions:
      - target: complete
        condition: "data.get('confirmed')"

  - name: complete
    is_end: true
    prompt: "All set!"

subflows:
  kb_acquisition:
    name: kb-acquisition
    stages:
      - name: ask_url
        is_start: true
        prompt: "What is the URL of the knowledge base?"
        schema:
          type: object
          properties:
            collected_url:
              type: string
              format: uri
        transitions:
          - target: confirm_url
            condition: "data.get('collected_url')"

      - name: confirm_url
        is_end: true
        prompt: "Got it: {{ collected_url }}"
```

Inline definitions are loaded by `_load_single_subflow()` when it finds the subflow name as a key in `wizard_config["subflows"]`.

### File-Based Definitions

For larger subflows, define them in separate YAML files. The loader searches two paths relative to the parent config file:

1. **Adjacent file**: `<name>.yaml` next to the main config file.
2. **Subdirectory**: `subflows/<name>.yaml` under the main config directory.

```
project/
  wizard.yaml               # Main wizard config
  kb_acquisition.yaml        # Option 1: adjacent file
  subflows/
    kb_acquisition.yaml      # Option 2: subdirectory
```

The loader tries each location in order and uses the first match. If the subflow is defined both inline and as a file, the inline definition takes precedence.

#### Where a subflow name may point

Both locations are bounded to the wizard's **config tree**, which is fixed when the outermost wizard is loaded and does not move as the loader follows names from one file to the next.

A subflow name may address a subdirectory (`shared/kb_acquisition` resolves under the config directory), and a nested subflow may name a sibling *above* its own directory — `cfg/subflows/a.yaml` naming `../shared` reaches `cfg/shared.yaml`, which is plainly inside the tree and is the ordinary shape of a shared-fragment directory. A name that leaves the tree — with `..`, or by being an absolute path — raises `PathEscapeError` (a `ValueError` subclass, so an existing `except ValueError` still catches it) rather than loading.

The distinction matters because a name is spelled relative to the file that wrote it, so *where it resolves from* moves with each hop while *what it may reach* does not. Bounding each hop to its own directory instead would refuse the `../shared` case above; resolving everything from the outermost directory would silently load a different file rather than refuse.

Both candidate locations are checked, and a name that escapes under either is refused rather than silently resolved as the other. The name comes out of config *content* rather than from a caller, so an escaping one would otherwise pull in a foreign state machine along with its transitions, transforms and function references.

#### Which tree

The tree is the directory the load started from. Two callers set it explicitly:

| Caller | Argument | Tree |
|---|---|---|
| `WizardConfigLoader.load(path, ...)` | *(none)* | `path`'s own directory |
| `WizardConfigLoader.load(path, ..., config_root=...)` | `config_root` | the given directory, which must contain `path` |
| `WizardReasoning.from_config` | `config_base_path` beside `wizard_config` | the declared base — `wizard_config` is bounded to it too |

Pass `config_root` for a wizard whose subflows deliberately live in a directory beside its own:

```python
# app/wizards/main.yaml naming ../shared/kb_acquisition
loader.load("app/wizards/main.yaml", config_root="app")
```

Widening the root keeps it a boundary — `app/shared/` comes inside the tree and nothing else does — where an on/off switch would admit everything. A `config_root` that does not contain the entry file is refused, since the two arguments then disagree about which tree is being loaded.

Declaring no `config_base_path` on a bot declares no tree and bounds nothing, which is the migration for a deployment that genuinely wants an absolute `wizard_config`.

> Containment is judged **lexically**: the name is what gets checked, and no symlink is followed while checking it. A symlink *inside* the tree that points outside it is therefore contained by this guard and can still widen where a permitted name lands — deliberately, since the symlink is part of the deployment's own tree rather than something a config name chose.

File-based subflows use the exact same YAML structure as any wizard config:

```yaml
# kb_acquisition.yaml
name: kb-acquisition
version: "1.0"

stages:
  - name: ask_url
    is_start: true
    prompt: "What is the URL of the knowledge base?"
    schema:
      type: object
      properties:
        collected_url:
          type: string
          format: uri
    transitions:
      - target: validate_url
        condition: "data.get('collected_url')"

  - name: validate_url
    prompt: "Checking access to {{ collected_url }}..."
    tools:
      - url_validator
    transitions:
      - target: confirm
        condition: "data.get('url_valid')"
      - target: ask_url

  - name: confirm
    is_end: true
    prompt: "Knowledge base verified and ready."
```

All loaded subflows are stored in `WizardFSM._subflow_registry`, a dict mapping subflow names to `WizardFSM` instances.

### Subflow lifecycle and ownership

A `WizardFSM` driven through its synchronous `step()` allocates a daemon
event-loop thread, so a wizard with subflows holds one per stepped flow.
Closing the parent releases them:

```python
with loader.load_from_dict(wizard_config) as fsm:
    fsm.step({"answer": "yes"})
# parent and every owned subflow released here
```

`close()` (and its async counterpart `aclose()`) cascades to the subflows
the parent **owns**. Every subflow the loader builds is parent-owned,
which covers the configuration-driven case entirely. Each child's close is
error-isolated, so one failing subflow cannot orphan the siblings
registered after it.

A subflow registered at runtime declares its ownership explicitly:

```python
# Default: the parent owns it and closes it.
parent.register_subflow("verify_kb", subflow_fsm)

# The caller built this one and still holds it — the parent's close
# leaves it alone.
parent.register_subflow("shared_lookup", subflow_fsm, owns=False)
```

Pass `owns=False` when the subflow's lifecycle belongs to the caller —
closing an FSM that another holder is still stepping would tear it down
mid-flight. Re-registering a name replaces both the subflow and its
ownership, so a name is owned iff its most recent registration said so.

## Nested Subflows

Because `WizardState.subflow_stack` is a list, subflows can trigger other subflows. When a nested subflow completes, control returns to its immediate parent (not the root wizard).

```yaml
# Main wizard pushes "setup_project" subflow
# "setup_project" subflow pushes "collect_credentials" subflow

# Stack during deepest nesting:
# [0] SubflowContext(subflow_network="setup_project", ...)
# [1] SubflowContext(subflow_network="collect_credentials", ...)
#
# subflow_depth = 2
```

On pop, `SubflowManager.handle_pop()` removes the top entry, and the wizard is back in the next subflow on the stack, or in the main flow when none is left.

Which FSM is active is always read from the stack, with `SubflowManager.fsm_for_state()`:

```python
def fsm_for_state(self, state: WizardState) -> WizardFSM:
    if state.subflow_stack:
        subflow = self._fsm.get_subflow(state.subflow_stack[-1].subflow_network)
        if subflow is not None:
            return subflow
    return self._fsm
```

`SubflowManager.stage_for_state()` returns the metadata of the stage the state is at, from that FSM. Neither object remembers an active FSM or stage, because one wizard serves all of a bot's conversations and each may be in a different subflow.

## Example: Knowledge Base Acquisition Subflow

This end-to-end example demonstrates a bot-building wizard that delegates knowledge base setup to a reusable subflow.

### Parent Wizard (`bot_builder.yaml`)

```yaml
name: bot-builder
version: "1.0"

stages:
  - name: welcome
    is_start: true
    prompt: "What kind of bot would you like to build?"
    schema:
      type: object
      properties:
        bot_type:
          type: string
          enum: [qa, tutor, companion]
    transitions:
      - target: "_subflow"
        condition: "data.get('bot_type') == 'qa'"
        subflow:
          network: kb_acquisition
          return_stage: configure_personality
          data_mapping:
            bot_type: source_type
          result_mapping:
            kb_url: knowledge_base_url
            document_count: kb_doc_count
      - target: configure_personality
        condition: "data.get('bot_type')"

  - name: configure_personality
    prompt: "How should your bot communicate?"
    schema:
      type: object
      properties:
        tone:
          type: string
          enum: [formal, casual, friendly]
    transitions:
      - target: complete
        condition: "data.get('tone')"

  - name: complete
    is_end: true
    prompt: >
      Your {{ bot_type }} bot is ready!
      {% if knowledge_base_url %}
      Knowledge base: {{ knowledge_base_url }}
      ({{ kb_doc_count }} documents indexed)
      {% endif %}
      Tone: {{ tone }}
```

### Subflow (`subflows/kb_acquisition.yaml`)

```yaml
name: kb-acquisition
version: "1.0"

stages:
  - name: ask_source
    is_start: true
    prompt: "Where is your knowledge base? Provide a URL or upload path."
    schema:
      type: object
      properties:
        kb_url:
          type: string
    transitions:
      - target: ingest
        condition: "data.get('kb_url')"

  - name: ingest
    prompt: "Indexing {{ kb_url }}... This may take a moment."
    tools:
      - kb_indexer
    schema:
      type: object
      properties:
        document_count:
          type: integer
    transitions:
      - target: done
        condition: "data.get('document_count', 0) > 0"
      - target: ask_source

  - name: done
    is_end: true
    response_template: "Indexed {{ document_count }} documents from {{ kb_url }}."
```

### Conversation Flow

1. User says "qa" at `welcome` stage.
2. Condition matches the subflow transition. `SubflowContext` is created and pushed:
   - `parent_stage = "welcome"`
   - `parent_data = {"bot_type": "qa"}`
   - `return_stage = "configure_personality"`
   - `result_mapping = {"kb_url": "knowledge_base_url", "document_count": "kb_doc_count"}`
3. `data_mapping` copies `bot_type` as `source_type` into the subflow's initial data.
4. Subflow runs through `ask_source` -> `ingest` -> `done`.
5. At `done` (end stage), `SubflowManager.should_pop()` returns `True`.
6. `done`'s `response_template` renders first, while the subflow's data is still in place, so `document_count` and `kb_url` interpolate. The message is prepended to the turn.
7. `SubflowManager.handle_pop()` restores parent data and applies `result_mapping`:
   - Parent data `{"bot_type": "qa"}` is restored.
   - Subflow's `kb_url` is mapped to `knowledge_base_url`.
   - Subflow's `document_count` is mapped to `kb_doc_count`.
8. Parent wizard resumes at `configure_personality` with the enriched data, rendering its own template after the subflow's.
