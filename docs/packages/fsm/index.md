# FSM (Finite State Machine) Package

The FSM package provides a powerful and flexible framework for building state machines in Python. It enables you to create complex workflows, orchestrate API calls, manage resources, and build sophisticated data processing pipelines.

## Features

### Core Capabilities

- **Core FSM Engine**: Robust state machine implementation with support for complex transitions and data flows
- **Multiple Execution Strategies**: Depth-first, breadth-first, and resource-optimized traversal strategies
- **Execution Modes**: Synchronous, asynchronous, batch, and streaming execution engines
- **Configuration-Driven**: Define FSMs using YAML/JSON configuration or programmatically

### Data Handling Modes

- **COPY Mode** (default): Safe concurrent processing with data isolation
- **REFERENCE Mode**: Memory-efficient processing with optimistic locking
- **DIRECT Mode**: High-performance in-place modifications

### Resource Management

Comprehensive lifecycle management with pooling for:

- Database connections with transaction support
- HTTP clients with retry logic
- File system resources
- Custom resource providers

For LLM integration, see the [dataknobs-llm package](../llm/index.md).

### Transform Functions

Interface-based transform system with:

- Validation functions for data quality
- Transform functions for data manipulation
- State test functions for conditional logic
- Extensive function library

### Integration Patterns

Production-ready patterns for:

- ETL workflows (FULL_REFRESH, INCREMENTAL, UPSERT, APPEND)
- API orchestration with multi-service coordination
- Error recovery with retry and circuit breaker patterns
- File processing pipelines

For LLM/AI workflows, see the [dataknobs-llm package](../llm/index.md).

### Advanced Features

- Hierarchical state machines with PushArc support
- Transaction management with commit/rollback
- Execution history tracking and auditing
- Configurable data isolation for sub-networks
- Health monitoring and metrics

### API Design

- **SimpleFSM**: Synchronous API for straightforward workflows (works in all contexts)
- **AsyncSimpleFSM**: Native async API for async/await contexts
- **AdvancedFSM**: For debugging, stepping, and hooks

## Quick Links

- [Quick Start Guide](quickstart.md) - Get started with FSM in 5 minutes
- [API Documentation](../../api/dataknobs-fsm.md) - Complete API reference
- [Patterns Guide](patterns/index.md) - Pre-built integration patterns
- [Examples](examples/index.md) - Real-world usage examples

## Installation

```bash
pip install dataknobs-fsm
```

Or with optional dependencies:

```bash
# With PostgreSQL database support
pip install dataknobs-fsm[postgres]

# With a single vector store (pick what you use)
pip install dataknobs-fsm[faiss]
pip install dataknobs-fsm[pgvector]
pip install dataknobs-fsm[chroma]

# With all extras
pip install dataknobs-fsm[all]
```

The vector backends are separate extras so you install only the store you
use; `dataknobs-fsm[vector]` remains available as a roll-up of all three.
Note that `chroma` (and therefore `vector` and `all`) pulls chromadb,
which currently carries an unfixed upstream advisory — prefer the narrow
extra for the store you actually need.

Other database backends (SQLite, DuckDB, Elasticsearch, S3) come from
`dataknobs-data`, a base dependency — install its extra for the backend
in use, e.g. `pip install 'dataknobs-data[duckdb]'`.

For LLM functionality, install the separate LLM package:
```bash
pip install dataknobs-llm
```

## Basic Usage

### Using SimpleFSM API

```python
from dataknobs_fsm.api.simple import SimpleFSM
from datetime import datetime

# Create custom functions
def validate_data(state):
    """Custom validation function."""
    if 'required_field' not in state.data:
        raise ValueError("Missing required field")
    return state.data

def process_data(state):
    """Transform function for processing."""
    data = state.data.copy()
    data['processed'] = True
    data['timestamp'] = datetime.now().isoformat()
    return data

# Define FSM configuration
config = {
    "name": "data_processor",
    "states": [
        {"name": "start", "is_start": True},
        {"name": "validate"},
        {"name": "process"},
        {"name": "end", "is_end": True}
    ],
    "arcs": [
        {
            "from": "start",
            "to": "validate",
            "transform": {"type": "registered", "name": "validate"}
        },
        {
            "from": "validate",
            "to": "process",
            "transform": {"type": "registered", "name": "process"}
        },
        {"from": "process", "to": "end"}
    ]
}

# Initialize FSM with custom functions
fsm = SimpleFSM(
    config,
    custom_functions={
        'validate': validate_data,
        'process': process_data
    }
)

# Execute the FSM
result = fsm.process(
    {"required_field": "value", "input": "data"}
)
print(result)  # {"final_state": "end", "data": {"required_field": "value", "input": "data", "processed": True, "timestamp": "..."}, ...}
```

### Using AdvancedFSM API

```python
import asyncio
from dataknobs_fsm.api.advanced import (
    create_advanced_fsm, ExecutionMode, ExecutionHook
)

# Set up execution hooks for monitoring
hooks = ExecutionHook(
    on_state_enter=lambda state: print(f"Entering: {state}"),
    on_state_exit=lambda state: print(f"Exiting: {state}"),
    on_error=lambda error: print(f"Error: {error}")
)

# Create FSM via factory (accepts config dict, YAML path, or FSM instance)
fsm = create_advanced_fsm(
    "fsm_config.yaml",
    execution_mode=ExecutionMode.STEP_BY_STEP
)
fsm.set_hooks(hooks)

async def run_workflow():
    test_data = {"input": "data"}

    # Step-by-step execution (step() returns StepResult)
    async with fsm.execution_context(test_data) as context:
        while True:
            result = await fsm.step(context)
            print(f"  {result.from_state} -> {result.to_state}")

            if not result.success or result.is_complete or result.transition == "none":
                break

    # Or run with profiling
    profile = await fsm.profile_execution(test_data)
    print(f"Execution time: {profile['total_time']:.4f}s")
    print(f"Transitions: {profile['transitions']}")

asyncio.run(run_workflow())
```

### Using Configuration

This pipeline gates entry on required fields with a built-in **validator**,
renames a field with a built-in **transformer**, then applies an **inline**
transform — using only the in-tree function library (no external resources, so
it runs as-is). Built-in functions are referenced as `validators.<Name>` /
`transformers.<Name>`; `params` are their constructor/factory keyword arguments.

```yaml
# fsm_config.yaml
name: data_processor
data_mode: COPY  # or REFERENCE or DIRECT

states:
  - name: validate
    is_start: true
    # A pre-validator gates entry: records missing a required field are failed.
    pre_validators:
      - type: builtin
        name: validators.RequiredFieldsValidator
        params:
          fields: ["user_id", "data"]
    # A built-in transformer renames data -> payload.
    transforms:
      - type: builtin
        name: transformers.map_fields
        params:
          mapping: {data: payload}
  - name: process
    transforms:
      - type: inline
        code: |
          def transform(data, context):
              data["processed"] = True
              return data
  - name: done
    is_end: true

arcs:
  - from: validate
    to: process
  - from: process
    to: done
```

```python
from dataknobs_fsm.api.simple import SimpleFSM

fsm = SimpleFSM("fsm_config.yaml")

ok = fsm.process({"user_id": "123", "data": "input"})
# ok["success"] is True; ok["data"] == {"user_id": "123", "payload": "input", "processed": True}

missing = fsm.process({"data": "input"})
# missing["success"] is False — the required-field validator gated entry

fsm.close()
```

## Architecture

The FSM package is built with a modular, layered architecture:

### Core Components

#### State Management
- `StateDefinition`: Template for states with schemas and validation
- `StateInstance`: Runtime state instances with data and context
- `StateTest`, `ValidityTest`: Condition checking functions

#### Arc System
- `ArcDefinition`: Transition definitions with optional transforms
- `ArcExecution`: Runtime arc execution with resource management
- `PushArc`: Hierarchical composition for sub-networks

#### Execution Engine
- `AsyncExecutionEngine`: The single engine that runs all execution; the
  synchronous public APIs drive it through an async→sync bridge
- `BatchExecutor`: Optimized batch processing
- `StreamExecutor`: Stream processing with backpressure

##### Which loop a synchronous call runs on

`FSM.execute()` takes the same pair, for the same reason — it drives the same
engine, and two calls otherwise run on two throwaway loops, neither of them the
FSM's own:

```python
with SyncLoopBridge() as bridge:
    fsm.execute(record, bridge=bridge, timeout=30.0)
```

It *reports* an expiry in its result rather than raising it, as
`SimpleFSM.process(timeout=)` does; the executors raise, because they return
lists and statistics with no envelope to put it in.

The synchronous executors reach the engine through a
[`SyncLoopBridge`](https://kbs-labs.github.io/dataknobs/packages/common/sync-bridge/)
scoped to the **operation** — one `execute_batch`, one `execute_batches`, one
`execute_stream` — so every item, batch and record of a call runs on one loop,
and a discarded executor leaves no thread behind.

That is enough only while nothing outlives the call. An FSM's async resources
do: `AsyncDatabaseResourceAdapter` opens its `AsyncDatabase` on first use and
keeps it open across acquisitions, so it belongs to whichever loop opened it.
A pooled backend is then unusable from any other loop, and says so by naming
the connection rather than the loop —
`InterfaceError: cannot perform operation: another operation is in progress`.

Pass `bridge=` when that applies. It is the caller's loop; nothing in the
executor closes it:

```python
from dataknobs_common import SyncLoopBridge

# Several surfaces over one FSM, agreeing about which loop its resources
# belong to. `fsm.get_sync_bridge()` is the one SimpleFSM already uses.
with SyncLoopBridge() as bridge:
    batch = BatchExecutor(fsm, parallelism=4, bridge=bridge)
    stream = StreamExecutor(fsm, bridge=bridge)
    batch.execute_batches(records)
    stream.execute_stream(pipeline)
```

`timeout=` bounds the whole operation, however many items or records it
carries, and raises `TimeoutError` on expiry. It is the only upper bound a
caller blocked inside a `def` has; the default, `None`, waits for as long as
the work takes.

The bound is on the **work**. When the executor opens its own loop, closing
that loop afterwards cancels whatever the expired call left running and waits
up to five seconds for it to unwind, so the worst case a caller can observe is
`timeout` plus that. Prompt cancellation costs a single loop iteration and the
difference is unmeasurable; the budget is only spent by cleanup that awaits
something slow or ignores cancellation, and the alternative is destroying that
cleanup mid-flight. A `bridge=` you supply is not closed by the executor and
adds nothing.

#### Data Handling
- `DataModeHandler`: Abstract interface for data operations
- `CopyModeHandler`: Safe concurrent processing
- `ReferenceModeHandler`: Memory-efficient with locking
- `DirectModeHandler`: High-performance in-place operations

#### Resource Management
- `ResourceManager`: Central resource lifecycle control
- `ResourcePool`: Connection pooling with health checks
- Specialized providers for databases, HTTP, LLM, filesystem

#### Function System
- Interface-based design with `ITransformFunction`, `IValidationFunction`
- Extensive function library for common operations
- Custom function registration support

## Use Cases

### Data Processing Pipelines

- ETL workflows with multiple data sources and targets
- Data validation and quality checks
- Format transformation and normalization
- Batch and stream processing modes

### API Orchestration

- Multi-service API coordination
- Rate limiting and quota management
- Retry logic with exponential backoff
- Circuit breaker patterns for fault tolerance

### LLM/AI Workflows

> **Note**: LLM functionality has moved to the [dataknobs-llm package](../llm/index.md).

The dedicated LLM package provides:
- Multi-provider LLM support (OpenAI, Anthropic)
- FSM-based conversation flows
- Prompt templating and versioning
- RAG integration and caching
- A/B testing and metrics

See the [LLM package documentation](../llm/index.md) for details.

### File Processing

- Batch file processing with multiple formats
- Parallel processing with resource constraints
- Progress tracking and resumption
- Error handling and partial failure recovery

### Stream Processing

- Real-time data ingestion and transformation
- Backpressure handling and flow control
- Window-based aggregations
- Event-driven architectures

### Error Recovery Patterns

- Configurable retry strategies
- Circuit breakers with health monitoring
- Fallback and compensation logic
- Dead letter queue handling

## Key Concepts

### Understanding the Two Mode Types

The FSM package has two distinct mode concepts that are often confused:

#### DataHandlingMode - HOW data is managed
Controls how individual states handle data internally:

| Mode | Description | Use Case |
|------|-------------|----------|
| **COPY** | Creates deep copies of data for safe concurrent processing | Default mode, best for multi-threaded environments |
| **REFERENCE** | Works with data references using optimistic locking | Large datasets, database-backed workflows |
| **DIRECT** | Operates directly on source data | Single-threaded, high-performance scenarios |

#### ProcessingMode - HOW MANY records to process
Controls the execution strategy for record volume:

| Mode | Description | Use Case |
|------|-------------|----------|
| **SINGLE** | Process one record at a time | Simple record-by-record operations |
| **BATCH** | Process multiple records in batches | Optimizing database operations, transactions |
| **STREAM** | Process continuous streams of data | Large files, real-time data |

**Key Difference**: DataHandlingMode is about memory safety and concurrency *within* states, while ProcessingMode is about throughput and how many records to handle at once. They work together but address different concerns.

#### Common Combinations

| Use Case | ProcessingMode | DataHandlingMode | Why |
|----------|---------------|------------------|-----|
| Web API requests | SINGLE | COPY | Each request isolated, concurrent safety |
| ETL pipeline | BATCH | COPY | Transaction boundaries, rollback support |
| Large file streaming | STREAM | REFERENCE | Memory efficiency for continuous data |
| High-speed validation | SINGLE | DIRECT | Maximum performance, simple operations |
| Database bulk updates | BATCH | COPY | Transaction safety for batches |

### Execution Strategies

A strategy decides which arc the engine takes when more than one has a condition
that holds. Set it with `execution_strategy` in the configuration:

| Strategy | Takes | When to Use |
|----------|-------------|-------------|
| `depth_first` (default) | The highest priority arc | Most workflows |
| `breadth_first` | The highest priority arc to a state this run has not left yet | Workflows with loops that should try each branch |
| `resource_optimized` | The arc that declares the fewest resources of its own | Resource-constrained environments |

Arcs are offered in priority order, so priority settles whatever the strategy
does not. Stepping an FSM through `AdvancedFSM` does not use the strategy.

### Function Types

Functions can be registered and used throughout the FSM:

| Type | Description | Example |
|------|-------------|---------|
| **inline** | Lambda expressions or code strings | `"lambda state: {**state.data, 'name': state.data['name'].upper()}"` |
| **builtin** | Library functions (`validators.<Name>` / `transformers.<Name>`) | `{"type": "builtin", "name": "transformers.map_fields", "params": {"mapping": {"a": "b"}}}` |
| **custom** | Functions/classes from Python modules | `{"type": "custom", "module": "myapp.transforms", "name": "MyTransform"}` |
| **registered** | Runtime-registered functions | `{"type": "registered", "name": "process_data"}` |

## Next Steps

- **Getting Started**: Follow the [Quick Start Guide](quickstart.md) for a hands-on introduction
- **Examples**: Explore [real-world examples](examples/index.md) with complete code
- **API Reference**: Read the [API Documentation](../../api/dataknobs-fsm.md) for detailed reference
- **Patterns**: Learn about [Integration Patterns](patterns/index.md) for common scenarios

### [Guides](guides/index.md): Deep dive into specific features:
- [Data Modes Guide](guides/data-modes.md) - Choosing the right data operation mode
- [Resource Management](guides/resources.md) - Managing external resources
- [Streaming Guide](guides/streaming.md) - Building stream processing workflows
- [CLI Usage](guides/cli.md) - Using the FSM command-line interface
