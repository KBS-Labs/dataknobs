# Advanced API Reference

> **📖 Also see:** [Auto-generated API Reference](../../../api/reference/fsm.md) - Complete documentation from source code docstrings

This page provides curated examples and usage patterns. The auto-generated reference provides exhaustive technical documentation with all methods, parameters, and type annotations.

---

## Overview

The Advanced API provides fine-grained control over FSM execution, including step-by-step execution, breakpoints, tracing, profiling, and debugging capabilities. This API is designed for complex workflows requiring detailed control and monitoring.

## AdvancedFSM Class

The `AdvancedFSM` class provides advanced execution control features for FSM workflows.

### Initialization

```python
from dataknobs_fsm import AdvancedFSM, ExecutionMode, FSM

# The first parameter is `config`, and it takes any of the four: an FSM
# instance, a path, or a config dict.
fsm_instance = FSM(...)
advanced_fsm = AdvancedFSM(
    fsm_instance,
    execution_mode=ExecutionMode.STEP_BY_STEP,
    custom_functions={'my_func': my_function}
)

# Equivalently, straight from a file
advanced_fsm = AdvancedFSM(
    "path/to/config.yaml",
    execution_mode=ExecutionMode.STEP_BY_STEP,
)

# Or use factory function
from dataknobs_fsm import create_advanced_fsm

advanced_fsm = create_advanced_fsm(
    config="path/to/config.yaml",  # or dict or FSM instance
    custom_functions={'my_func': my_function}
)
```

### Execution Modes

```python
from dataknobs_fsm import ExecutionMode

# Available modes
ExecutionMode.STEP_BY_STEP  # Execute one transition at a time
ExecutionMode.BREAKPOINT    # Stop at specific states
ExecutionMode.TRACE         # Full execution tracing
ExecutionMode.PROFILE       # Performance profiling
ExecutionMode.DEBUG         # Debug mode with detailed logging
```

## Step-by-Step Execution

Execute FSM one step at a time with full control:

### Synchronous Step Execution

```python
from dataknobs_fsm.core.data_modes import DataHandlingMode

# Create execution context
context = advanced_fsm.create_context(
    data={'input': 'value'},
    data_mode=DataHandlingMode.COPY,
    initial_state='start'  # Optional
)

# Execute single step
result = advanced_fsm.execute_step_sync(context, arc_name=None)

# Check result
print(f"Transition: {result.from_state} -> {result.to_state}")
print(f"Success: {result.success}")
print(f"At breakpoint: {result.at_breakpoint}")
print(f"Complete: {result.is_complete}")
```

### Asynchronous Step Execution

```python
# Create async context
async with advanced_fsm.execution_context(data, initial_state='start') as context:
    # Execute single step
    result = await advanced_fsm.step(context, arc_name=None)

    # Check result (returns StepResult, same as execute_step_sync)
    print(f"Transition: {result.from_state} -> {result.to_state}")
    print(f"Success: {result.success}")
    print(f"At breakpoint: {result.at_breakpoint}")
    print(f"Complete: {result.is_complete}")
```

### What a Step Runs

A step does what one transition of a full run does:

1. On the first step, enter the initial state: run its pre-validators,
   transforms and validators.
2. Evaluate the conditions of the arcs that leave the current state, and choose
   one by priority and execution strategy.
3. Run the chosen arc's transform.
4. Enter the target state: run its pre-validators, transforms and validators.

Each function gets a `FunctionContext` holding the resources its state or arc
declares. They are acquired for the step and released before it returns, so a
context can be dropped after any step.

`result.success` is `False` when:

| Cause | Where the record is |
|-------|---------------------|
| A validator refuses the record, or raises | In the state it came from, with the data it had before the arc's transform. Correct the data and step again. A change the transform made inside a nested value is not undone. |
| A condition raises anything but a `ValidationError` | In the state it was in. A condition that raises `ValidationError` has answered "no". |
| The arc's transform raises | In the state it was in |
| A state transform raises | In the target state, which is listed in `result.failed_states` |

A step does not enter the subflow of a push arc. It moves straight to the arc's
target state. Use a full run for an FSM that has subflows.

Synchronous functions run on the event loop during a step, one at a time. A full
run moves them to worker threads. Make a function that does slow I/O `async`.

### StepResult Object

```python
from dataknobs_fsm import StepResult

# StepResult contains:
result.from_state      # State transitioning from
result.to_state        # State transitioned to
result.transition      # Arc/transition name
result.data_before     # Data snapshot before transition
result.data_after      # Data snapshot after transition
result.duration        # Execution time in seconds
result.success         # Whether transition succeeded
result.error           # Error message if failed
result.at_breakpoint   # Whether stopped at breakpoint
result.is_complete     # Whether reached end state
```

## Breakpoints

Set breakpoints to pause execution at specific states:

### Managing Breakpoints

```python
# Add breakpoint
advanced_fsm.add_breakpoint("validate_data")

# Remove breakpoint
advanced_fsm.remove_breakpoint("validate_data")

# Clear all breakpoints
advanced_fsm.clear_breakpoints()

# Get current breakpoints
breakpoints = advanced_fsm.breakpoints  # Returns set of state names
```

### Running to Breakpoint

```python
# Synchronous execution (returns StepResult | None)
context = advanced_fsm.create_context(data)
result = advanced_fsm.run_until_breakpoint_sync(context, max_steps=1000)
if result:
    print(f"Stopped at: {result.to_state}")

# Asynchronous execution (returns StepResult | None)
async with advanced_fsm.execution_context(data) as context:
    result = await advanced_fsm.run_until_breakpoint(context, max_steps=1000)
    if result and result.at_breakpoint:
        print(f"Stopped at breakpoint: {result.to_state}")
```

## Execution Hooks

There are two hook systems: **AdvancedFSM-level hooks** for state enter/exit events, and
**engine-level hooks** for transition events (pre-transition, post-transition, error).

### AdvancedFSM State Hooks

Monitor state enter/exit events via `ExecutionHook`:

```python
from dataknobs_fsm import ExecutionHook

hooks = ExecutionHook(
    on_state_enter=lambda state: print(f"Entering: {state}"),
    on_state_exit=lambda state: print(f"Exiting: {state}"),
    on_error=lambda error: print(f"Error: {error}")
)

advanced_fsm.set_hooks(hooks)
```

### Engine-Level Transition Hooks

Monitor individual transitions via the execution engine. `AsyncExecutionEngine`
supports pre-transition, post-transition, and error hooks. Hooks can be sync or
async functions (async hooks are automatically awaited):

```python
from dataknobs_fsm.execution.async_engine import AsyncExecutionEngine

engine = AsyncExecutionEngine(fsm, enable_hooks=True)

# Pre-transition: called before each transition with (context, arc)
engine.add_pre_transition_hook(lambda ctx, arc: print(f"About to transition via {arc}"))

# Post-transition: called after each successful transition with (context, arc)
engine.add_post_transition_hook(lambda ctx, arc: print(f"Transitioned via {arc}"))

# Error: called on transition failure with (context, arc, exception)
engine.add_error_hook(lambda ctx, arc, exc: print(f"Error: {exc}"))

# Async hooks are also supported
async def async_pre_hook(context, arc):
    await log_transition(arc)

engine.add_pre_transition_hook(async_pre_hook)

# Disable all hooks
engine = AsyncExecutionEngine(fsm, enable_hooks=False)
```

## Tracing

Trace execution for debugging and analysis:

### Synchronous Tracing

```python
# Execute with tracing
trace = advanced_fsm.trace_execution_sync(
    data={'input': 'value'},
    initial_state='start',
    max_steps=1000
)

# Analyze trace
for entry in trace:
    print(f"[{entry['timestamp']}] {entry['from_state']} -> {entry['to_state']}")
    print(f"  Transition: {entry['transition']}")
    print(f"  Data: {entry['data']}")
```

### Asynchronous Tracing

```python
# Execute with async tracing
trace = await advanced_fsm.trace_execution(
    data={'input': 'value'},
    initial_state='start'
)
```

## Profiling

Profile FSM execution for performance optimization:

### Synchronous Profiling

```python
# Profile execution
profile = advanced_fsm.profile_execution_sync(
    data={'input': 'value'},
    initial_state='start',
    max_steps=1000
)

# Analyze profile
print(f"Total time: {profile['total_time']}s")
print(f"Transitions: {profile['transitions']}")
print(f"States visited: {profile['states_visited']}")
print(f"Avg transition time: {profile['avg_transition_time']}s")

# State-specific timings
for state, times in profile['state_times'].items():
    print(f"{state}:")
    print(f"  Count: {times['count']}")
    print(f"  Avg: {times['avg']}s")
    print(f"  Min: {times['min']}s")
    print(f"  Max: {times['max']}s")
```

### Asynchronous Profiling

```python
# Profile async execution
profile = await advanced_fsm.profile_execution(
    data={'input': 'value'},
    initial_state='start'
)
```

## History Tracking

Track execution history for audit and analysis:

### Enable History

```python
# Enable history tracking (storage backend is optional)
advanced_fsm.enable_history(max_depth=100)

# Check if enabled
if advanced_fsm.history_enabled:
    print(f"Max depth: {advanced_fsm.max_history_depth}")
```

### Access History

```python
# Get history
history = advanced_fsm.get_history()

# Get execution steps
steps = advanced_fsm.execution_history

# Save history
await advanced_fsm.save_history()

# Load history
await advanced_fsm.load_history("history_id")
```

### Storage Backends

History is persisted via pluggable storage backends. All backends use the
`UnifiedDatabaseStorage` implementation, which works with any `dataknobs_data`
`AsyncDatabase` backend.

```python
from dataknobs_fsm.storage.base import StorageConfig, StorageBackend, StorageFactory

# Config-driven creation (factory selects the backend from the enum)
config = StorageConfig(backend=StorageBackend.MEMORY)
storage = StorageFactory.create(config)
await storage.initialize()

advanced_fsm.enable_history(storage=storage)
```

Available backends: `MEMORY`, `FILE`, `SQLITE`, `POSTGRES`, `MONGODB`,
`ELASTICSEARCH`, `S3`. Backend selection is driven by `StorageConfig.backend`
(the enum), so no redundant `'type'` key in `connection_params` is needed.

Convenience subclasses `InMemoryStorage` and `FileStorage` apply
backend-specific defaults automatically.

`StorageConfig` — along with the other FSM runtime configs (`PoolConfig`,
`IOConfig`, the streaming `StreamConfig`, and `ResourceConfig`) — is a frozen
`StructuredConfig` subclass: it is **dict-loadable** (`StorageConfig.from_dict({"backend": "file", ...})`,
where `Enum` fields accept their raw string value) and **immutable** (use
`dataclasses.replace(config, batch_size=500)` to derive a modified copy).
`to_dict()` gives an in-process round-trip; `to_json_dict()` renders `Enum`
members as values for a JSON round-trip. These imperative config objects are
distinct from the declarative Pydantic FSM loader schema (`config/schema.py`),
which is unchanged.

The pattern/runtime consumers built from these configs — `CircuitBreaker`,
`Bulkhead`, `ErrorRecoveryWorkflow`, `APIOrchestrator`, `DatabaseETL`,
`FileProcessor`, `StreamContext`, `AsyncStreamContext`, and `ResourcePool` —
build through `StructuredConfigConsumer`, so each accepts a config mapping
directly via `Cls.from_config({...})` alongside the typed-config constructor,
and exposes a typed read-only `self.config`. `ResourcePool` additionally
carries a required `provider` collaborator (a live resource provider, not
config data): it keeps its back-compat `ResourcePool(provider, config=None)`
positional shortcut — the provider is threaded through the mixin's collaborator
channel — and `ResourcePool.from_config(config, provider=provider)` delivers it
alongside the config (mirroring `PostgresEventBus`'s `connection_string`
shortcut).

### Database Injection

`UnifiedDatabaseStorage` (and its subclasses `InMemoryStorage`, `FileStorage`)
accept pre-built `AsyncDatabase` instances. This enables connection pool
sharing across components and simplifies testing.

```python
from dataknobs_data.backends.memory import AsyncMemoryDatabase
from dataknobs_fsm.storage.database import UnifiedDatabaseStorage
from dataknobs_fsm.storage.base import StorageConfig, StorageBackend

# Share an existing database instance with FSM storage
shared_db = AsyncMemoryDatabase()  # or any AsyncDatabase from a pool

config = StorageConfig(backend=StorageBackend.MEMORY)
storage = UnifiedDatabaseStorage(config, database=shared_db)
await storage.initialize()  # skips factory creation, uses shared_db

advanced_fsm.enable_history(storage=storage)
```

The `database` and `steps_database` parameters are keyword-only:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `database` | `None` | Pre-built `AsyncDatabase` for history records. When provided, `_setup_backend()` skips factory creation. |
| `steps_database` | `None` | Separate `AsyncDatabase` for step records. Defaults to `database` when omitted. |

When both parameters are `None` (the default), the storage creates its own
database via the factory. When history and step records share a single
database instance, `UnifiedDatabaseStorage` automatically adds an `EXISTS`
filter on the type-specific field (`history_data` or `step_data`) to each
query, preventing record-type collisions. This works across all backends.

The factory also supports injection via keyword arguments:

```python
storage = StorageFactory.create(config, database=shared_db)
```

### Querying Histories

Use `query_histories()` to search execution histories with filters:

```python
# Filter by builtin keys
results = await storage.query_histories({"fsm_name": "my_fsm"})
results = await storage.query_histories({"status": "completed"})
results = await storage.query_histories({"failed": True})

# Time range filtering
results = await storage.query_histories({
    "start_time_after": 1710000000.0,
    "start_time_before": 1710100000.0,
})

# Pagination
results = await storage.query_histories({"fsm_name": "my_fsm"}, limit=10, offset=20)
```

#### Supported Filter Keys

| Key | Type | Description |
|-----|------|-------------|
| `fsm_name` | `str` | Exact match on FSM name |
| `data_mode` | `str` | Exact match on data handling mode |
| `status` | `str` | Exact match on status string |
| `start_time_after` | `float` | Histories started at or after this timestamp |
| `start_time_before` | `float` | Histories started at or before this timestamp |
| `failed` | `bool` | `True` for histories with failures, `False` for clean runs |
| `metadata.<key>` | `Any` | Exact match on a metadata field (see below) |

Unknown filter keys are logged as warnings and ignored.

#### Metadata Filtering

When saving a history with metadata, those metadata fields become queryable
using dot-notation filter keys:

```python
# Save histories with domain-specific metadata
await storage.save_history(history_a, metadata={"work_order_id": "WO-001", "scope_id": "S-A"})
await storage.save_history(history_b, metadata={"work_order_id": "WO-002", "scope_id": "S-B"})

# Filter by a single metadata field
results = await storage.query_histories({"metadata.work_order_id": "WO-001"})

# Filter by multiple metadata fields (AND semantics)
results = await storage.query_histories({
    "metadata.work_order_id": "WO-001",
    "metadata.scope_id": "S-A",
})

# Combine metadata filters with builtin filters
results = await storage.query_histories({
    "fsm_name": "order_processor",
    "metadata.work_order_id": "WO-001",
})
```

Metadata filtering uses query-level filtering (not post-filtering), so
pagination with `limit` and `offset` works correctly — the limit applies
to matched results, not to pre-filtered results.

!!! note "Backend compatibility"
    Metadata filtering is supported on **all** backends.  SQL backends
    (PostgreSQL, SQLite, DuckDB) use native JSON path extraction in the
    query layer, while memory and file backends use `Record.get_value()`
    dot-notation traversal.

#### Symmetry kwargs: `filter_metadata=` and `sort=`

For callers composing FSM history with the `dataknobs-bots` registry
layer (which exposes ``filter_metadata=`` / ``sort=`` /
``limit=``/``offset=`` on `ArtifactRegistry.query`,
`GeneratorRegistry.list_definitions`, etc.), `query_histories`
accepts the same kw-only surface so the consumer sees one shape:

```python
from dataknobs_data import SortSpec, SortOrder

# Symmetry form (equivalent to filters={"metadata.tenant_id": "acme"}).
results = await storage.query_histories(
    filter_metadata={"tenant_id": "acme"},
)

# Both forms AND-combine — `filter_metadata` is purely additive over
# any `metadata.X` entries already in `filters`:
results = await storage.query_histories(
    filters={"metadata.work_order_id": "WO-001"},
    filter_metadata={"tenant_id": "acme"},
)

# `sort=` overrides the default `start_time DESC` ordering with a
# multi-key spec pushed down to the database query.  The default
# is preserved when `sort=` is `None`.
results = await storage.query_histories(
    filter_metadata={"tenant_id": "acme"},
    sort=[
        SortSpec(field="fsm_name", order=SortOrder.ASC),
        SortSpec(field="start_time", order=SortOrder.DESC),
    ],
)

# `filters=` is now optional — `None` is equivalent to `{}`.
all_histories = await storage.query_histories(limit=50)
```

`limit`/`offset` are positional with defaults `100`/`0` for
back-compat; existing CLI / tooling call sites that pass them
positionally are unchanged.

#### Return Value

Each result dict contains:

| Field | Type | Description |
|-------|------|-------------|
| `id` | `str` | Execution ID |
| `fsm_name` | `str` | FSM name |
| `data_mode` | `str` | Data handling mode |
| `status` | `str` | Execution status |
| `start_time` | `float \| None` | Start timestamp |
| `end_time` | `float \| None` | End timestamp (None if in progress) |
| `total_steps` | `int` | Total steps executed |
| `failed_steps` | `int` | Number of failed steps |
| `metadata` | `dict` | Metadata dict passed to `save_history()` |

### Saving Steps with Metadata

`save_step` accepts a `metadata=` kwarg that lands in the underlying
record's metadata column.  Combined with `load_steps`'s symmetry
kwargs (`filter_metadata=`, `sort=`, `limit=`, `offset=`), this makes
per-step cross-cutting context (tenant, correlation, audit) filterable
end-to-end without mixing it into the structural step payload:

```python
# Save with metadata
await storage.save_step(
    "exec-1",
    step,
    metadata={"tenant_id": "acme", "correlation_id": "corr-42"},
)

# Filter on the metadata channel via the symmetry kwarg
acme_steps = await storage.load_steps(
    "exec-1", filter_metadata={"tenant_id": "acme"},
)

# AND-combines with the positional `filters=` (data-column equality)
state_a_acme = await storage.load_steps(
    "exec-1",
    filters={"state_name": "state_a"},
    filter_metadata={"tenant_id": "acme"},
)

# Sort + pagination push down to the database query
from dataknobs_data import SortSpec, SortOrder
asc = await storage.load_steps(
    "exec-1",
    sort=[SortSpec(field="timestamp", order=SortOrder.ASC)],
    limit=10,
    offset=0,
)

# `limit=0` honors Python-slice semantics (empty result)
empty = await storage.load_steps("exec-1", limit=0)
assert empty == []
```

## Resource Management

Register and manage external resources. This surface is shared with
`SimpleFSM` and `AsyncSimpleFSM` — the same three members mean the same thing
on all three classes.

```python
from dataknobs_fsm.resources.base import BaseResourceProvider

# Register from a dict. With a `type`, it is a configuration file's resource
# entry without its name, and builds that provider:
#   advanced_fsm.register_resource("files", {"type": "filesystem", "config": {...}})
# Without one, it is static data: `acquire()` returns the `data` mapping.
advanced_fsm.register_resource("defaults", {"data": {"region": "us-east-1"}})

# Register a provider instance for anything else. `acquire` and `release` are
# the two abstract members; `validate`, `health_check` and `get_metrics` have
# usable defaults on the base class.
class ConnectionProvider(BaseResourceProvider):
    def __init__(self, name, pool):
        super().__init__(name)     # BaseResourceProvider takes (name, config=None)
        self._pool = pool

    def acquire(self, **kwargs):
        return self._pool.checkout()

    def release(self, resource):
        self._pool.checkin(resource)

    def close(self):          # `aclose` instead if teardown must be awaited
        self._pool.dispose()

# `pool` is your own connection pool — the FSM never constructs it, it only
# calls the three methods above and tears the provider down on close.
advanced_fsm.register_resource("db", ConnectionProvider("db", pool))

assert advanced_fsm.get_resources() == ["defaults", "db"]
```

`get_resources()` also lists what the configuration's `resources` section
declares, first. Resources stay open between steps, traces and profiles. Close
the `AdvancedFSM` when you are done with it, with `close()`, `await aclose()` or
a `with` block. That closes the configured resources as well as the registered
ones. If you passed in an `FSM` instance that other code still uses, close the
`AdvancedFSM` only once that code has finished: they share the same resources.

Name the teardown method for what it is: `register_resource` rejects a
synchronous `aclose()` or an awaited `close()` outright, because a provider
whose teardown is misnamed cannot be torn down correctly by any caller. See
[the resources guide](../guides/resources.md)
for the convention and for `unclosed_providers`.

## Database Atomicity

`AdvancedFSM` does not provide a transaction-strategy coordinator. Database
atomicity is driven by the dataknobs-data transaction primitives, which stage
writes and commit them atomically (or discard them all on error):

```python
from dataknobs_data import async_database_factory

db = async_database_factory.create(backend="sqlite", path="workflow.db")
await db.connect()

# All-or-nothing: both writes commit together, or neither does.
async with db.transaction(policy="strict") as tx:
    await tx.create(record_a)
    await tx.upsert(id_b, record_b)
```

Inside FSM workflows, the `DatabaseTransaction` function and
`BatchCommit(atomicity="require")` provide the same guarantee at the
transform/state level. See the [database functions
guide](../guides/database-functions.md).

## FSM Inspection

Inspect FSM structure and state:

### Get Available Transitions

```python
# Get transitions from a state, highest priority first
transitions = advanced_fsm.get_available_transitions("process_data")

for trans in transitions:
    print(f"Arc: {trans['name']} -> {trans['target']}")
    print(f"Has pre-test: {trans['has_pre_test']}")
    print(f"Has transform: {trans['has_transform']}")
```

### Inspect State

```python
# Inspect state configuration
state_info = advanced_fsm.inspect_state("validate")

print(f"Name: {state_info['name']}")
print(f"Is start: {state_info['is_start']}")
print(f"Is end: {state_info['is_end']}")
print(f"Resources: {state_info['resources']}")
print(f"Arcs: {state_info['arcs']}")
```

### Visualize FSM

```python
# Generate GraphViz DOT format
dot = advanced_fsm.visualize_fsm()

# Save to file
with open("fsm.dot", "w") as f:
    f.write(dot)

# Convert to image
# dot -Tpng fsm.dot -o fsm.png
```

### Validate Network

```python
# Validate FSM consistency
validation = await advanced_fsm.validate_network()

if validation['valid']:
    print("FSM is valid")
else:
    for issue in validation['issues']:
        print(f"Issue: {issue['type']}")
        if issue['type'] == 'unreachable_states':
            print(f"  States: {issue['states']}")

print(f"Stats: {validation['stats']}")
```

## FSMDebugger

Interactive debugger for FSM execution:

### Initialize Debugger

```python
from dataknobs_fsm import FSMDebugger

# Create debugger
debugger = FSMDebugger(advanced_fsm)

# Start debugging session
debugger.start(
    data={'input': 'value'},
    initial_state='start'  # Optional
)
```

### Debugging Commands

```python
# Step through execution
result = debugger.step()

# Continue to breakpoint
state = debugger.continue_to_breakpoint()

# Inspect data
value = debugger.inspect("field.subfield")  # Dot notation
all_data = debugger.inspect()  # All data

# Watch variables
debugger.watch("status", "data.status")
debugger.unwatch("status")
debugger.print_watches()

# Print state information
debugger.print_state()

# Get detailed state info
info = debugger.inspect_current_state()

# Get execution history
history = debugger.get_history(limit=10)

# Reset debugger
debugger.reset(new_data)  # Optional new data
```

### Interactive Debugging Example

```python
def debug_fsm(config, test_data):
    # Create advanced FSM
    fsm = create_advanced_fsm(config)

    # Set breakpoints
    fsm.add_breakpoint("validation")
    fsm.add_breakpoint("error_handler")

    # Create debugger
    debugger = FSMDebugger(fsm)
    debugger.start(test_data)

    # Interactive debugging loop
    while True:
        debugger.print_state()
        cmd = input("debug> ")

        if cmd == "step" or cmd == "s":
            result = debugger.step()
            if result.is_complete:
                print("Execution complete")
                break

        elif cmd == "continue" or cmd == "c":
            state = debugger.continue_to_breakpoint()
            if not state:
                print("Execution complete")
                break

        elif cmd.startswith("inspect "):
            path = cmd[8:]
            value = debugger.inspect(path)
            print(f"{path} = {value}")

        elif cmd.startswith("watch "):
            parts = cmd[6:].split()
            if len(parts) == 2:
                debugger.watch(parts[0], parts[1])

        elif cmd == "watches":
            debugger.print_watches()

        elif cmd == "history":
            for step in debugger.get_history(5):
                print(f"  {step.from_state} -> {step.to_state}")

        elif cmd == "quit" or cmd == "q":
            break

        else:
            print("Commands: step, continue, inspect <path>, watch <name> <path>, watches, history, quit")
```

## Execution Strategies

Replace the strategy the FSM is configured with on this instance's engine:

```python
from dataknobs_fsm.execution.common import TraversalStrategy

# Set execution strategy
advanced_fsm.set_execution_strategy(TraversalStrategy.DEPTH_FIRST)
# Options: DEPTH_FIRST, BREADTH_FIRST, RESOURCE_OPTIMIZED
```

The value `"depth_first"` is accepted in place of the member, and anything that
is not a strategy raises `ValueError`.

A step chooses between arcs as a full run does: by priority, highest first, and
by this strategy. Without a call, it uses the
[`execution_strategy`](../index.md#execution-strategies) in the configuration.

## Data Handlers

Data handling is selected by **mode**, not by injecting a handler. Each state
resolves its handler on entry from its own `data_mode` (falling back to the
FSM's default), and there are three:

| Mode | Handler | What it does |
|---|---|---|
| `COPY` | `CopyModeHandler` | Deep-copies data on entry, so a state's mutations cannot reach the caller's object. The default |
| `REFERENCE` | `ReferenceModeHandler` | Passes the same object through, tracking modifications |
| `DIRECT` | `DirectModeHandler` | Passes the object through untracked — the cheapest and the least safe |

Set it per state in configuration, or as the FSM's default:

```yaml
data_mode:
  default: copy

networks:
  - name: main
    states:
      - name: enrich
        data_mode: reference    # this state only
```

The modes, what each costs, and how to choose between them are covered in the
[Data Modes guide](../guides/data-modes.md), which also documents the
`DataHandler` ABC in full.

**Supplying a custom handler is not currently reachable.** `DataModeManager`
holds a fixed three-entry table keyed by `DataHandlingMode` and exposes no way
to register a fourth, so a handler you write has neither a key to be stored
under nor a setter to store it. An `AdvancedFSM.set_data_handler()` method
previously appeared here; it assigned to an attribute the execution engine
never read, so every handler passed to it was silently ignored. It has been
removed rather than left to look like a route that works.

## Complete Example

Here's a complete example using the Advanced API:

```python
import asyncio
from dataknobs_fsm import create_advanced_fsm, ExecutionMode, ExecutionHook

async def debug_workflow():
    # Create FSM with custom functions
    fsm = create_advanced_fsm(
        "workflow.yaml",
        custom_functions={
            'validate': lambda data: data.get('valid', False),
            'transform': lambda data: {'processed': True, **data}
        }
    )

    # Enable history tracking
    fsm.enable_history(max_depth=100)

    # Set breakpoints
    fsm.add_breakpoint("validation")
    fsm.add_breakpoint("error_state")

    # Configure hooks
    fsm.set_hooks(ExecutionHook(
        on_state_enter=lambda s: print(f"-> {s}"),
        on_error=lambda e: print(f"Error: {e}")
    ))

    # Test data
    test_data = {
        'id': 123,
        'valid': True,
        'data': 'test'
    }

    # Profile execution
    print("Profiling execution...")
    profile = await fsm.profile_execution(test_data)
    print(f"Total time: {profile['total_time']}s")

    # Trace execution
    print("\nTracing execution...")
    trace = await fsm.trace_execution(test_data)
    for entry in trace:
        print(f"  {entry['from_state']} -> {entry['to_state']}")

    # Step-by-step execution
    print("\nStep-by-step execution...")
    async with fsm.execution_context(test_data) as context:
        while True:
            # Check available transitions
            state_name = context.current_state
            transitions = fsm.get_available_transitions(state_name)

            if not transitions:
                print("No more transitions")
                break

            # Execute step (returns StepResult)
            result = await fsm.step(context)

            print(f"  {result.from_state} -> {result.to_state}")

            if not result.success or result.is_complete or result.transition == "none":
                print("Execution complete")
                break

            # Check if at breakpoint
            if result.at_breakpoint:
                print(f"Breakpoint hit at {result.to_state}")
                # Could add interactive debugging here

    # Get history
    history = fsm.get_history()
    if history:
        print(f"\nExecution history: {len(history.steps)} steps")

    # Validate network
    validation = await fsm.validate_network()
    print(f"\nFSM valid: {validation['valid']}")

# Run the example
asyncio.run(debug_workflow())
```

## Best Practices

### 1. Resource Cleanup

Always ensure proper cleanup:

```python
async with advanced_fsm.execution_context(data) as context:
    # Resources automatically cleaned up
    result = await advanced_fsm.step(context)
    if not result.success:
        print(f"Step failed: {result.error}")
```

### 2. Error Handling

Handle errors appropriately:

```python
result = advanced_fsm.execute_step_sync(context)
if not result.success:
    print(f"Error: {result.error}")
    # Handle error condition
```

### 3. Performance Monitoring

Use profiling for optimization:

```python
# Profile to find bottlenecks
profile = advanced_fsm.profile_execution_sync(data)

# Find slowest states
slowest = max(profile['state_times'].items(),
              key=lambda x: x[1]['avg'])
print(f"Slowest state: {slowest[0]} ({slowest[1]['avg']}s avg)")
```

### 4. Debugging Production Issues

Use tracing for production debugging:

```python
# Enable tracing for specific execution
advanced_fsm.execution_mode = ExecutionMode.TRACE
trace = await advanced_fsm.trace_execution(problematic_data)

# Analyze trace
for entry in trace:
    if 'error' in entry.get('to_state', ''):
        print(f"Error transition: {entry}")
```

## API Reference

### AdvancedFSM Methods

| Method | Description | Returns |
|--------|-------------|---------|
| `create_context(data, data_mode, initial_state)` | Create execution context | ExecutionContext |
| `execute_step_sync(context, arc_name)` | Execute single step (sync) | StepResult |
| `step(context, arc_name)` | Execute single step (async) | StepResult |
| `run_until_breakpoint(context, max_steps)` | Run to breakpoint (async) | StepResult \| None |
| `run_until_breakpoint_sync(context, max_steps)` | Run to breakpoint (sync) | StepResult \| None |
| `trace_execution(data, initial_state)` | Trace execution (async) | List[Dict] |
| `trace_execution_sync(data, initial_state, max_steps)` | Trace execution (sync) | List[Dict] |
| `profile_execution(data, initial_state)` | Profile execution (async) | Dict |
| `profile_execution_sync(data, initial_state, max_steps)` | Profile execution (sync) | Dict |
| `add_breakpoint(state_name)` | Add breakpoint | None |
| `remove_breakpoint(state_name)` | Remove breakpoint | None |
| `clear_breakpoints()` | Clear all breakpoints | None |
| `set_hooks(hooks)` | Set execution hooks | None |
| `enable_history(storage, max_depth)` | Enable history tracking | None |
| `disable_history()` | Disable history tracking | None |
| `register_resource(name, resource)` | Register a provider, by instance or config dict | None |
| `get_resources()` | Names of the registered providers | list[str] |
| `unclosed_providers` | *(property)* Providers whose teardown did not complete | Mapping[str, str] |
| `unreleased_resources` | *(property)* Resources whose release failed, by `(owner_id, resource_name)` | Mapping[tuple[str, str], str] |
| `get_available_transitions(state_name)` | Get available transitions | List[Dict] |
| `inspect_state(state_name)` | Inspect state config | Dict |
| `visualize_fsm()` | Generate DOT visualization | str |
| `validate_network()` | Validate FSM network | Dict |

### FSMDebugger Methods

| Method | Description | Returns |
|--------|-------------|---------|
| `start(data, initial_state)` | Start debug session | None |
| `step()` | Execute single step | StepResult |
| `continue_to_breakpoint()` | Continue to breakpoint | StepResult \| None |
| `inspect(path)` | Inspect data at path | Any |
| `watch(name, path)` | Add watch expression | None |
| `unwatch(name)` | Remove watch | None |
| `print_watches()` | Print all watches | None |
| `print_state()` | Print state info | None |
| `inspect_current_state()` | Get state details | Dict |
| `get_history(limit)` | Get execution history | List[StepResult] |
| `reset(data)` | Reset debugger | None |

## Next Steps

- [Simple API](simple.md) - Simpler API for basic use cases
- [CLI Guide](../guides/cli.md) - Command-line interface and debugging
- [Examples](../examples/index.md) - Complete examples using Advanced API

