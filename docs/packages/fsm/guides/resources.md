# Resource Management Guide

## Overview

The DataKnobs FSM package provides comprehensive resource management for external services and dependencies. Resources are managed through a central ResourceManager that handles acquisition, release, pooling, and health monitoring.

## Understanding Resources

Resources represent external dependencies that your FSM needs to interact with:
- Database connections
- File systems
- HTTP services
- LLM providers
- Custom services

### Key Features

- **Automatic Lifecycle Management**: Resources are acquired when needed and released when done
- **Connection Pooling**: Efficient reuse of connections
- **Health Monitoring**: Health checks and metrics tracking
- **Owner Tracking**: Track which states own which resources
- **Cleanup Guarantees**: Automatic cleanup on errors or completion

## Resource Interface

All resources implement the `IResourceProvider` protocol:

```python
from dataknobs_fsm.resources.base import IResourceProvider, ResourceHealth, ResourceMetrics
from typing import Any, Protocol, runtime_checkable

@runtime_checkable
class IResourceProvider(Protocol):
    """Interface for resource providers."""

    def acquire(self, **kwargs) -> Any:
        """Acquire a resource."""
        ...

    def release(self, resource: Any) -> None:
        """Release a resource."""
        ...

    def validate(self, resource: Any) -> bool:
        """Validate that a resource is still valid."""
        ...

    def health_check(self) -> ResourceHealth:
        """Check the health of the resource provider."""
        ...

    def get_metrics(self) -> ResourceMetrics:
        """Get resource metrics."""
        ...
```

## Resource Manager

The ResourceManager handles all resource lifecycle operations:

```python
from dataknobs_fsm.resources.manager import ResourceManager
from dataknobs_fsm.resources.database import DatabaseResourceAdapter

# Create resource manager
manager = ResourceManager()

# Register a database resource
db_resource = DatabaseResourceAdapter(
    name="main_db",
    backend="postgresql",
    connection_string="postgresql://user:pass@localhost/db"
)
manager.register_provider("database", db_resource)

# Acquire resource with owner tracking
resource = manager.acquire("database", owner_id="state_123")

# Use resource...

# Release when done
manager.release("database", owner_id="state_123")

# Or use context manager
with manager.resource_context("database", owner_id="state_456") as db:
    # Use database
    pass  # Automatically released
```

### Resource Status and Metrics

```python
# Get resource status
status = manager.get_resource_status("database")
print(f"Active connections: {status['active_count']}")
print(f"Current owners: {status['owners']}")

# Get metrics
metrics = manager.get_metrics("database")
print(f"Total acquisitions: {metrics['database'].total_acquisitions}")
print(f"Average hold time: {metrics['database'].average_hold_time}s")

# Health check
health = manager.health_check("database")
print(f"Database health: {health['database']}")  # ResourceHealth.HEALTHY
```

## Built-in Resource Adapters

### Database Resource

Connect to any database supported by dataknobs_data:

```python
from dataknobs_fsm.resources.database import DatabaseResourceAdapter

# Create database resource
db_resource = DatabaseResourceAdapter(
    name="postgres_db",
    backend="postgresql",
    host="localhost",
    port=5432,
    database="mydb",
    user="user",
    password="pass"
)

# Register with manager
manager.register_provider("database", db_resource)

# Use in FSM
from dataknobs_fsm.api.simple import SimpleFSM

fsm = SimpleFSM(config)
# Or declare the resource to the constructor as a dict, which is built the way
# a configuration file's entry is
fsm = SimpleFSM(
    config,
    resources={
        "database": {
            "type": "database",
            "config": {"backend": "postgres", "host": "localhost", "database": "mydb"},
        }
    },
)
```

#### Supported Backends

Via dataknobs_data integration:
- PostgreSQL
- MySQL
- SQLite
- Memory (for testing)
- File-based databases

### File System Resource

Manage file system operations:

```python
from dataknobs_fsm.resources.filesystem import FileSystemResource

# Create filesystem resource
fs_resource = FileSystemResource(
    name="data_fs",
    base_path="/data/processing",
    temp_dir="/tmp/fsm",
    auto_cleanup=True
)

manager.register_provider("filesystem", fs_resource)

# Acquire and use
with manager.resource_context("filesystem", "state_123") as fs:
    # Read file
    content = fs.read("input.csv")

    # Write file
    fs.write("output.json", processed_data)

    # Create temp file
    temp_path = fs.create_temp()
```

### HTTP Service Resource

Manage HTTP connections:

```python
from dataknobs_fsm.resources.http import HTTPServiceResource

# Create HTTP resource
http_resource = HTTPServiceResource(
    name="api_service",
    base_url="https://api.example.com",
    timeout=30,
    headers={"Authorization": "Bearer token"},
    max_retries=3
)

# A response is a dict: "status", "headers" and the decoded "body"
with http_resource.session_context() as session:
    response = http_resource.get("/users/123", session=session)
    data = response["body"]
```

A request that fails raises `ResourceError`. Its message gives the status and
its standard phrase (`HTTP 404: Not Found`), or the type of the last error
(`Request failed after 3 attempts (URLError)`), never the server's or the
transport's own text, which can carry a credential from the URL. The original is
the error's `__cause__`. Its `operation` is the method and path, without the query
string or host. After five failures in one session, further requests on
it raise `ResourceError` without being sent until the circuit's wait has passed.

### LLM Resource

> **Note**: LLM functionality has moved to the [dataknobs-llm package](../../llm/index.md).

For LLM integration, use the dedicated LLM package which provides:
- Multi-provider LLM support (OpenAI, Anthropic)
- Conversation management with FSM-based flows
- Prompt templating and versioning
- RAG integration and caching

**Quick example:**
```python
from dataknobs_llm import create_llm_provider, LLMConfig

# Create LLM provider
config = LLMConfig(
    provider="openai",
    model="gpt-4",
    api_key="your-key",
    temperature=0.7
)
llm = create_llm_provider(config)

# Use with conversation manager
response = await llm.acomplete("Analyze this text")
```

See the [LLM package documentation](../../llm/index.md) for complete details.

## Resource Pooling

A provider is pooled when it is registered with a `pool_config`, as below, and
only then. A resource entry's `connection_pool_size`, `timeout_seconds`,
`retry_attempts`, `retry_delay_seconds` and `health_check_interval` are checked
when a configuration file or a resource dict declares them, but neither builds a
pool from them or applies them: the provider is registered unpooled.

Configure connection pooling for better performance:

```python
from dataknobs_fsm.resources.pool import ResourcePool, PoolConfig

# Configure pool
pool_config = PoolConfig(
    min_size=2,
    max_size=10,
    idle_timeout=300,  # 5 minutes
    acquire_timeout=30
)

# Register pooled resource
db_resource = DatabaseResourceAdapter(name="db", backend="postgresql")
manager.register_provider("database", db_resource, pool_config=pool_config)

# Pool metrics
pool_metrics = manager.get_metrics("database_pool")
print(f"Pool size: {pool_metrics['database_pool'].size}")
print(f"Available: {pool_metrics['database_pool'].available}")
```

### When acquisition waits

`acquire_timeout` bounds one situation only: every resource the pool is
allowed to create is already out on loan. There, a release by another holder
is the only thing that can satisfy the caller, so the pool waits for one.

Any other time — a resource sitting idle, or the pool below `max_size` — the
caller is served immediately. An empty pool under its limit creates a
resource rather than waiting, so `min_size=0` costs a lazy first
construction, not `acquire_timeout` seconds.

Pass `timeout=0` to `acquire()` for a resource only if one can be had
without waiting; it raises `ResourceError` rather than blocking.

## Resource Requirements in FSM

Define resource requirements in FSM configuration:

### Configuration-Based Requirements

```yaml
networks:
  - name: main
    resources:
      - database
      - filesystem
    states:
      - name: process_data
        resources:
          - database  # This state needs database
        functions:
          transform:
            type: custom
            name: process_with_db
```

### Code-Based Requirements

```python
from dataknobs_fsm.functions.base import ResourceConfig

# Define resource requirements. ``configure_from_requirements`` acquires each
# resource by ``name`` (honoring its ``timeout``) from the providers already
# registered on the manager.
requirements = [
    ResourceConfig(
        name="database",
        type="postgresql",
        connection_params={"host": "localhost", "port": 5432},
        timeout=30,
    ),
    ResourceConfig(
        name="cache",
        type="redis",
        connection_params={"host": "localhost", "port": 6379},
    ),
]

# Configure resources from requirements
resources = manager.configure_from_requirements(requirements, owner_id="state_123")
```

## Resources in FSM functions (the injection contract)

A function never acquires its own resource. The engine acquires every resource
a **state** or **arc** declares and injects it into the function's
`FunctionContext.resources`, keyed by resource **name**. A resource-bearing
function reads it from there:

```python
from dataknobs_fsm.functions.base import ITransformFunction

class WriteRow(ITransformFunction):
    def __init__(self, resource_name: str) -> None:
        self.resource_name = resource_name

    async def transform(self, data, context):
        db = context.require_resource(self.resource_name)   # raises if not declared
        await db.upsert(table="rows", records=[data], key_columns=["id"])
        return data

    def get_transform_description(self) -> str:
        return "write a row"
```

`context.require_resource(name)` returns the injected resource or raises a
clear `TransformError` naming the resource — the same error contract the
built-in [database functions](database-functions.md) use. (You can also read
`context.resources[name]` directly.)

### State vs arc declaration

The same function works whether the resource is declared on a **state** or on
an **arc**. The arc **transform** and the arc **condition** (pre-test) receive
the arc's resources; resources are acquired once for the scope of the
invocation (acquired before the retry loop and reused across attempts) and
released afterward.

A step through `AdvancedFSM` supplies the same resources as a full run.

```yaml
resources:
  - name: target_db
    type: async_database
    config: {type: file, path: /data/out.json}
states:
  - name: start
    is_start: true
  - name: done
    is_end: true
arcs:
  # Declare resources on the arc — the transform (and a condition, if any)
  # receives target_db in context.resources.
  - from: start
    to: done
    resources: [target_db]
    transform: {type: registered, name: write_row}
```

### Name-based vs role-based access

Two access models, both supported, neither forced:

- **Name-based** (declare `resources` as a list of names, `resources: [<names>]`):
  read the resource by its declared name —
  `context.require_resource("target_db")`.
- **Role-based** (declare `resources` as a `{role: name}` map): resolve the
  logical role to its bound resource — `context.resource_for_role("database")`.
  This lets one function be reused across arcs that bind the same role to
  different concrete resources. The `{role: name}` map is also available at
  `context.metadata["resource_roles"]`. Both shapes are reachable from config:

```yaml
arcs:
  - from: start
    to: done
    # Bind a logical role to a concrete resource — role-based access.
    resources: {database: target_db}
    transform: {type: registered, name: role_writer}
```

```python
class RoleWriter(ITransformFunction):
    async def transform(self, data, context):
        db = context.resource_for_role("database")   # role -> name -> resource
        await db.upsert(table="rows", records=[data], key_columns=["id"])
        return data
```

(Equivalently, a programmatic arc may set `arc.required_resources =
{"database": "target_db"}` directly.)

### Resource-backed arc conditions

Because the arc **condition** receives the arc's resources too, a routing gate
can validate against a *reference resource* — the canonical "reject any row not
in a reference table" pattern. Declare the resource on the gate arc and resolve
it from the injected context:

```python
from dataknobs_data import Query
from dataknobs_fsm.functions.base import FunctionContext

async def country_in_reference(record, ctx: FunctionContext) -> bool:
    reference = ctx.resource_for_role("reference")        # role -> name -> resource
    rows = await reference.execute_query(Query())
    return record.get("country") in {r.get("id") for r in rows}
```

```python
config = {
    "states": [
        {"name": "read", "is_start": True},
        {"name": "validate"},
        {"name": "complete", "is_end": True},
        {"name": "rejected", "is_end": True, "emit_output": False},
    ],
    "arcs": [
        {"from": "read", "to": "validate", "name": "start"},
        # The gate arc declares its reference resource and a higher priority,
        # so a passing record is routed to `complete` deterministically.
        {"from": "validate", "to": "complete", "name": "valid",
         "condition": {"type": "registered", "name": "country_in_reference"},
         "resources": {"reference": "valid_countries"}, "priority": 10},
        {"from": "validate", "to": "rejected", "name": "invalid"},
    ],
    "resources": [
        {"name": "valid_countries", "type": "async_database",
         "config": {"type": "file", "path": "valid_countries.json"}},
    ],
}
fsm = AsyncSimpleFSM(
    config, custom_functions={"country_in_reference": country_in_reference}
)
```

A condition that raises an *unexpected* error — `require_resource` on an
undeclared/missing resource, a failing reference lookup — is treated as a
genuine evaluation failure: the record surfaces as an **error**, not a silent
reject. (An infrastructure outage in the gate must not masquerade as a clean
data-quality drop.) To deliberately reject a record, the condition returns
falsy or raises `ValidationError`. The ETL pattern's
[validation gate](../patterns/etl.md#validation) builds this same gate shape for
its `validate` stage, and `ETLConfig.validation_resources` wires the arc's
reference resources for you (see
[Resource-backed validation](../patterns/etl.md#resource-backed-validation-validate-against-a-reference-table)).

### Custom context: `transform_context_factory`

`ExecutionContext.transform_context_factory` lets you wrap the built
`FunctionContext` in an application-specific context before it reaches a
transform. It is honored on the state and arc **transform** paths of both
engines. Arc **conditions** (pre-tests) keep the plain resource-bearing context
on every path — the factory's scope is transforms only:

```python
context.transform_context_factory = lambda fc: MyAppContext(fc)
```

## Resource Lifecycle

### How a run holds resources

The engine acquires a state's resources when the run enters the state and an
arc's when it takes the arc, and holds them under an owner that names the state
or arc **and the run**. Each `ExecutionContext` has its own `run_id`, and
`context.state_resource_owner(name)` and `context.arc_resource_owner(source,
target)` build the owner from it. So two runs in the same state at once,
concurrent `process` calls or the records of one batch, are two owners, and
each gets and gives back a handle of its own.

A state's resources are released when the run leaves the state. A state that
pushes into a sub-network keeps its resources until the run returns from it,
since the sub-network's states use them too. A run that ends inside a
sub-network (a failed transform, a dead end, the transition limit) never
returns, so the run releases each pushing state's resources as it ends,
innermost first. A sub-network that refuses entry (a pre-validator or
validator of its initial state says no) makes the pushing state current again,
still holding its resources, and they are released with it. Nothing a run
acquired outlives the run.

### Acquisition and Release Flow

```python
# Resource lifecycle in state execution
class StateExecution:
    def execute(self, state, context):
        owner_id = context.state_resource_owner(state.name)

        # 1. Acquire required resources
        for resource_name in state.resources:
            resource = manager.acquire(resource_name, owner_id)
            context.resources[resource_name] = resource

        try:
            # 2. Execute state with resources
            result = state.transform(context.data, context.resources)

            # 3. Release resources on success
            for resource_name in state.resources:
                manager.release(resource_name, owner_id)

            return result

        except Exception as e:
            # 4. Cleanup on error
            manager.release_all(owner_id)
            raise
```

### Owner Tracking

Resources are tracked by owner ID:

```python
# Check if owner has resource
if manager.has_resource("database", "state_123"):
    db = manager.get_resource("database", "state_123")

# Get all owners of a resource
owners = manager.get_resource_owners("database")
print(f"Database is used by: {owners}")

# Release all resources for an owner
manager.release_all("state_123")
```

### When a release fails

A provider's `release` can raise — a connection already gone, a handle the
provider no longer recognises. The manager treats the resource as handed back
either way:

- **`release(name, owner_id)`** drops the owner's tracking entry, then asks the
  provider. The provider's exception reaches the caller unchanged, but the
  owner no longer holds the resource, so `acquire` will not hand it out again
  and teardown will not release it a second time. The failure is also
  recorded in `unreleased_resources`.
- **`release_all(owner_id)`** attempts every resource the owner holds, so one
  failure does not strand the rest. If any failed it then raises an
  `ExceptionGroup` holding each failure, with a note naming the resource.

```python
try:
    manager.release_all("state_123")
except* ConnectionError as group:
    for error in group.exceptions:
        logger.warning("release failed: %s (%s)", error, error.__notes__)
```

An owner is matched exactly. Owner ids are often built from state names, which
may contain `":"`, and `release_all("o")` leaves the resources of an owner named
`"o:x"` alone.

Inside a run, the engine catches a failed release, logs it and goes on. At
teardown a failed release is recorded, not raised. Either way it is in
`unreleased_resources` — see
[Checking what teardown could not finish](#checking-what-teardown-could-not-finish).

## Custom Resources

Create custom resources by implementing the IResourceProvider interface:

```python
from dataknobs_fsm.resources.base import (
    BaseResourceProvider,
    ResourceHealth,
    ResourceStatus,
    ResourceMetrics
)

class RedisResourceProvider(BaseResourceProvider):
    def __init__(self, name: str, host: str, port: int = 6379):
        super().__init__(name, {"host": host, "port": port})
        self.host = host
        self.port = port
        self.client = None

    def acquire(self, **kwargs):
        import redis
        if not self.client:
            self.client = redis.Redis(host=self.host, port=self.port)
        self.status = ResourceStatus.ACTIVE
        return self.client

    def release(self, resource):
        self.status = ResourceStatus.IDLE
        # Keep connection for reuse

    def validate(self, resource):
        try:
            return resource.ping()
        except:
            return False

    def health_check(self):
        if self.validate(self.client):
            return ResourceHealth.HEALTHY
        return ResourceHealth.UNHEALTHY

    def close(self):
        if self.client:
            self.client.close()
            self.client = None

# Register custom resource
redis = RedisResourceProvider("cache", "localhost")
manager.register_provider("redis", redis)
```

## Resources From Dictionaries

A dict with a `type` is one entry of a configuration file's `resources:`,
without its `name` (that comes from the registration). It is checked by the
same schema and built by the same function as the configuration file's entry,
so it gets the same provider:

```python
manager.register_from_dict("files", {
    "type": "filesystem",
    "config": {"base_path": "/var/data"},
})
```

The type is one of `database`, `async_database`, `filesystem`, `http` or
`custom` (which names its provider with `config: {class: "pkg.module:Class"}`).
An unknown or upper-case type, or a provider parameter written beside `type`
rather than under `config`, raises `ValueError` naming the resource; so does a
provider that cannot be built (`llm` and `vector_store` have none here, and a
`custom` class may be missing, unimportable or refuse its `config`), with the
original error as the `__cause__`. Either kind of dict may carry a `name`, as a
configuration file's entry does, if it is the one being registered.

A dict without a `type` is static data. Its only key is `data`, and the
provider hands that value out; any other key raises `ValueError`:

```python
# Create simple provider from dict
manager.register_from_dict("config", {
    "data": {
        "api_key": "secret",
        "endpoint": "https://api.example.com"
    }
})

# Or create simple provider with static data
simple_provider = manager.create_simple_provider("settings", {"timeout": 30})
manager.register_provider("settings", simple_provider)
```

## Resource Health Monitoring

### Health Checks

```python
# Check specific resource health
health = manager.health_check("database")
if health["database"] == ResourceHealth.UNHEALTHY:
    # Handle unhealthy resource
    pass

# Check all resources
all_health = manager.health_check()
for name, status in all_health.items():
    print(f"{name}: {status}")
```

### Resource Metrics

Track resource usage:

```python
from dataknobs_fsm.resources.base import ResourceMetrics

# Get metrics for specific resource
metrics = manager.get_metrics("database")
db_metrics = metrics["database"]

print(f"Total acquisitions: {db_metrics.total_acquisitions}")
print(f"Active connections: {db_metrics.active_connections}")
print(f"Failed acquisitions: {db_metrics.failed_acquisitions}")
print(f"Average hold time: {db_metrics.average_hold_time}s")
print(f"Average acquisition time: {db_metrics.average_acquisition_time}s")

# Get all metrics
all_metrics = manager.get_metrics()
```

## Teardown: `close()` is sync, `aclose()` is awaited

A `ResourceManager` holds providers of unrelated types in one registry, so the
only thing it can route teardown on is the method's **name**:

| Method | Meaning |
|---|---|
| `close()` | synchronous teardown; never a coroutine |
| `aclose()` | teardown that must be awaited |

A provider wrapping an async transport — an `AsyncDatabase`, an async HTTP
client, an async connection pool — exposes `aclose()`. Spelling that teardown
`close` is refused at registration:

```python
class BadProvider(BaseResourceProvider):
    def acquire(self, **kwargs):
        return self._client

    def release(self, resource):
        pass

    async def close(self):        # wrong name for an awaited teardown
        await self._client.aclose()

manager.register_provider("bad", BadProvider("bad"))
# ValueError: Provider 'bad' defines an async close(). Resource teardown is
# synchronous by convention; name an awaitable teardown 'aclose()' so
# ResourceManager.cleanup() can await it.
```

The check runs at registration rather than at teardown because that is the last
moment the provider's author can still act on it. Without it, the synchronous
path calls `close()`, discards the coroutine it returns, and reports success —
so the teardown never runs and nothing says otherwise.

The mistake runs the other way too, and is refused the same way: a
**synchronous** method spelled `aclose()` is awaited, so its body runs and then
the `await` raises — a teardown that in fact completed gets recorded as one that
failed. On the synchronous path it is never called at all.

```python
class AlsoBad(BaseResourceProvider):
    def acquire(self, **kwargs):
        return self._handle

    def release(self, resource):
        pass

    def aclose(self):             # wrong name for a synchronous teardown
        self._handle.close()

manager.register_provider("bad", AlsoBad("bad"))
# ValueError: Provider 'bad' defines a synchronous aclose(). Resource teardown
# named 'aclose' is awaited by convention; name a synchronous teardown
# 'close()' so ResourceManager.close() can call it.
```

`cleanup()` is honoured as an alternate spelling of `aclose()` for providers
that already used it, and carries the same obligation to be awaitable. New
providers should use `aclose()`.

## Async Cleanup

The ResourceManager supports async cleanup for resources:

```python
import asyncio

async def cleanup_resources():
    # Async cleanup of all resources
    await manager.cleanup()

# Run cleanup
asyncio.run(cleanup_resources())
```

`cleanup()` does everything `close()` does and additionally awaits providers
exposing `aclose()`. From async code, prefer it — a synchronous `close()` has
no loop to await an `aclose()` on, and cannot start one, since `close()` is
reachable from `__exit__` where a loop may already be running in this thread.

### A manager that is tearing down refuses new providers

Both `close()` and `cleanup()` claim closure before they begin, and
`register_provider()` refuses from that moment on:

```python
await manager.cleanup()

manager.register_provider("late", provider)
# ResourceError: Resource manager is closed
#   .resource_name == "late"
#   .operation     == "register_provider"
```

This matters most *during* an awaited teardown rather than after it.
`cleanup()` suspends while it awaits each `aclose()`, and a provider
registered in that window would arrive too late to be swept and would then be
dropped by the registry clear that ends teardown — never closed, and not a
teardown failure, so not recorded in `unclosed_providers` either. Refusing the
registration is what keeps that from being silent: the caller gets the error
at the point of the mistake instead of an open transport nothing names.

It is the same condition and the same exception type `acquire()` already
raises for a closed manager, so a caller asking "did I use this after tearing
it down?" catches `ResourceError` once rather than one type per method.

## Checking what teardown could not finish

`unclosed_providers` records providers whose teardown did not complete — name
to reason. Empty is the normal answer, and asserting it is how a caller that
cares about resource lifetime checks that nothing was left open:

```python
with ResourceManager() as manager:
    manager.register_provider("db", db_resource)
    ...

assert not manager.unclosed_providers      # nothing was left open
```

Two populations are recorded:

- a provider whose teardown must be awaited (`aclose`) but was closed
  synchronously — the transport really is still open, and the record is what
  makes that diagnosable rather than invisible;
- a provider whose teardown raised. Teardown continues past a failure rather
  than abandoning the providers after it, and `close()` does not propagate the
  exception — it is reachable from `__exit__`, where raising would replace
  whatever the `with` body was raising.

Two things are easy to get wrong about it:

- **It is monotonic over the manager's life.** Entries accumulate and are never
  cleared. `close()` is terminal and empties the registry, so a second call
  finds nothing to close and would otherwise reset the record, erasing the
  first call's evidence.
- **A provider with no teardown method at all is not a member.** There was
  nothing to close, which is a legitimate shape.

The reason strings are diagnostic and may change. Assert on the keys.

### Resources a provider could not take back

`unreleased_resources` records every release whose provider raised, keyed by
`(owner_id, resource_name)` — during a run, where the engine logs it and goes
on, and at teardown:

```python
manager.close()

assert not manager.unreleased_resources    # every release succeeded
assert not manager.unclosed_providers      # every provider closed
```

Teardown hands back every resource still held before it closes the providers
that issued them. A failed release does not stop it: the other resources are
still released and every provider is still closed, and neither `close()` nor
`cleanup()` raises. The record is kept apart from `unclosed_providers` because
the two are independent — a provider can close cleanly after failing to take
one resource back. It is monotonic over the manager's life in the same way,
and its reason strings are likewise diagnostic.

A provider registered with a pool is the exception while the pool is open: its
resources go back to the pool, which logs a failure to release one and counts
it in the pool's metrics, so nothing reaches this record.

### From the FSM you actually hold

A consumer holds a `SimpleFSM`, an `AdvancedFSM` or an `AsyncSimpleFSM`, not a
`ResourceManager`. All three carry the same resource surface — register a
provider, list what is registered, read what teardown could not finish — so
the code below is the same on any of them:

```python
with AdvancedFSM(config) as fsm:              # or SimpleFSM(config)
    fsm.register_resource("db", db_provider)  # a provider, or a config dict
    assert fsm.get_resources() == ["db"]
    ...

assert not fsm.unclosed_providers             # nothing was left open
assert not fsm.unreleased_resources           # every release succeeded
```

All of it is synchronous, including on `AsyncSimpleFSM`: registering and
listing touch only the manager's own registry, and the records are read after
teardown has finished.

The manager is the built FSM's own on all three classes, so a resource the
configuration declares is built once, when the FSM is built, and closed with
the FSM.

The three *answers* differ, though, because their teardown paths do:

| Class | `close()` runs | Can report a skipped awaited teardown? |
|---|---|---|
| `AdvancedFSM` | the synchronous path | **yes** — this is the surface that case reaches |
| `SimpleFSM` | the async cleanup, via the shared bridge | no — an `aclose` provider is awaited |
| `AsyncSimpleFSM` | the async cleanup | no — awaits throughout |

`SimpleFSM` is the one worth reading twice: its `close()` is synchronous to
call but drives the awaited path, so unlike `AdvancedFSM.close()` it does not
skip a provider's `aclose()`. On all three, a teardown that *raised* is
recorded.

## Resource Patterns

### Resource Manager as Context Manager

```python
# Auto-cleanup with context manager
with ResourceManager() as manager:
    manager.register_provider("db", db_resource)

    # Use resources
    with manager.resource_context("db", "owner1") as db:
        result = db.query("SELECT * FROM users")

# Manager and all resources cleaned up automatically
```

### Shared Resource Manager

```python
# Singleton pattern for shared resources
class SharedResources:
    _instance = None
    _manager = None

    @classmethod
    def get_manager(cls):
        if cls._instance is None:
            cls._instance = cls()
            cls._manager = ResourceManager()
            cls._setup_resources()
        return cls._manager

    @classmethod
    def _setup_resources(cls):
        # Register shared resources
        cls._manager.register_provider(
            "database",
            DatabaseResourceAdapter("db", backend="postgresql")
        )
```

### Resource with FSM

```python
from dataknobs_fsm.api.simple import SimpleFSM

# Pass resources to FSM
fsm = SimpleFSM(
    config,
    resources={
        "database": {
            "type": "database",
            "config": {"backend": "postgres", "host": "localhost"},
        },
        "settings": {"data": {"region": "us-east-1"}},
    }
)

# Resources are registered with the FSM and available in states. One that
# cannot be built makes the constructor raise, naming it.
```

## Best Practices

### 1. Always Release Resources

Use context managers or try/finally:

```python
# Good - automatic cleanup
with manager.resource_context("database", owner_id) as db:
    result = db.query(sql)

# Also good - explicit cleanup
resource = manager.acquire("database", owner_id)
try:
    result = use_resource(resource)
finally:
    manager.release("database", owner_id)
```

### 2. Use Owner IDs

Always provide meaningful owner IDs, unique to whatever holds the resource.
The engine's own name the state or arc and the run, so two runs never share
one:

```python
# Good - traceable, and unique to this run
owner_id = context.state_resource_owner(state_name)
resource = manager.acquire("database", owner_id)

# Bad - generic owner
resource = manager.acquire("database", "state")
```

### 3. Monitor Resource Health

Regularly check resource health:

```python
# Periodic health check
import threading
import time

def monitor_resources():
    while True:
        health = manager.health_check()
        for name, status in health.items():
            if status != ResourceHealth.HEALTHY:
                logger.warning(f"Resource {name} is {status}")
        time.sleep(60)

monitor_thread = threading.Thread(target=monitor_resources, daemon=True)
monitor_thread.start()
```

### 4. Configure Appropriate Pools

Size pools based on workload:

```python
# High-throughput configuration
pool_config = PoolConfig(
    min_size=5,
    max_size=20,
    acquire_timeout=10
)

# Low-throughput configuration
pool_config = PoolConfig(
    min_size=1,
    max_size=5,
    idle_timeout=600  # Longer idle time
)
```

### 5. Handle Resource Errors

```python
from dataknobs_fsm.functions.base import ResourceError

try:
    resource = manager.acquire("database", owner_id, timeout=30)
except ResourceError as e:
    logger.error(f"Failed to acquire {e.resource_name}: {e}")
    # Use fallback or retry
```

This is also a `dataknobs_common.exceptions.ResourceError`, so a caller that
handles failures generically can catch that — or `DataknobsError` — and reach
it without knowing the FSM package's own names. The resource and the operation
are on `e.context` as well as on the attributes above, which is where anything
rendering the error generically will look for them.

Two consequences worth knowing. Code that maps exception types onto HTTP
statuses will render this as `503 Service Unavailable`, which is what you want:
the deployment could not reach something, and the request itself was fine. And
the message on these carries whatever the driver said — for a failed connect
that is frequently a connection string, credentials included — so mask it
rather than returning it to an untrusted caller.

## Common Pitfalls

### 1. Resource Leaks

```python
# ❌ Bad - resource not released
resource = manager.acquire("database", owner_id)
result = process(resource)
return result  # Resource never released!

# ✅ Good - proper cleanup
with manager.resource_context("database", owner_id) as resource:
    result = process(resource)
    return result
```

### 2. Not Tracking Owners

```python
# ❌ Bad - no owner tracking
db = db_resource.acquire()  # Direct acquisition

# ✅ Good - use manager with owner
db = manager.acquire("database", "state_123")
```

### 3. Ignoring Health Checks

```python
# ❌ Bad - no health validation
resource = manager.acquire("api", owner_id)
result = resource.call()  # Might be unhealthy!

# ✅ Good - validate health
if manager.validate_resource("api"):
    resource = manager.acquire("api", owner_id)
    result = resource.call()
else:
    # Handle unhealthy resource
    pass
```

## Troubleshooting

### Debug Resource Status

```python
# Get detailed resource information
all_resources = manager.get_all_resources()
for name, status in all_resources.items():
    print(f"\nResource: {name}")
    print(f"  Has provider: {status['provider_exists']}")
    print(f"  Has pool: {status['has_pool']}")
    print(f"  Active count: {status['active_count']}")
    print(f"  Owners: {status['owners']}")
```

### Common Issues

1. **Resource Timeout**: Increase acquire_timeout in pool config
2. **Pool Exhausted**: Increase max_size or reduce hold time
3. **Health Check Failures**: Check resource connectivity and credentials
4. **Memory Leaks**: Ensure all resources are released properly

## Conclusion

The DataKnobs FSM resource management system provides:

- **Centralized Management**: Single point for all resource operations
- **Owner Tracking**: Know who owns what resources
- **Health Monitoring**: Track resource health and metrics
- **Pooling Support**: Efficient resource reuse
- **Cleanup Guarantees**: Automatic cleanup on errors

Use the ResourceManager for all external dependencies to ensure proper lifecycle management.

## Next Steps

- [Streaming Guide](streaming.md) - Process large datasets with resources
- [Data Modes Guide](data-modes.md) - Understand data handling modes
- [API Reference](../../../api/dataknobs-fsm.md) - Resource API documentation
- [Pattern Catalog](../patterns/index.md) - Resource usage patterns