# Architecture

System design and technical architecture of DataKnobs Bots.

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Core Components](#core-components)
- [Data Flow](#data-flow)
- [Multi-Tenancy](#multi-tenancy)
- [Scaling Considerations](#scaling-considerations)
- [Design Patterns](#design-patterns)
- [Integration Points](#integration-points)
- [Performance Characteristics](#performance-characteristics)

---

## Overview

DynaBot is designed as a **stateless, configuration-driven framework** for building AI agents and chatbots. The architecture emphasizes:

- **Modularity**: Pluggable components for LLM, storage, memory, and reasoning
- **Scalability**: Stateless design enabling horizontal scaling
- **Flexibility**: Configuration-driven behavior without code changes
- **Extensibility**: Easy addition of custom tools, memory strategies, and middleware

### Key Architectural Principles

1. **Configuration First**: All behavior defined through configuration
2. **Stateless Execution**: No shared state between requests
3. **Async by Default**: Fully asynchronous for high concurrency
4. **Ecosystem Integration**: Leverages DataKnobs ecosystem components
5. **Clean Abstractions**: Clear interfaces for extensibility

---

## System Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Client Application                    │
└────────────────────────┬────────────────────────────────────┘
                         │
                         │ API Calls
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                          DynaBot                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │              Message Processing Pipeline             │   │
│  │  1. Middleware (Pre)                                 │   │
│  │  2. Context Building (Memory + Knowledge)            │   │
│  │  3. LLM Generation (with Reasoning)                  │   │
│  │  4. Tool Execution (if needed)                       │   │
│  │  5. Middleware (Post)                                │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │   Memory     │  │   Knowledge  │  │   Reasoning  │     │
│  │              │  │     Base     │  │   Strategy   │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
│                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │     Tools    │  │  Middleware  │  │   Prompts    │     │
│  │   Registry   │  │              │  │   Builder    │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└──────────────┬───────────────────────────────────┬─────────┘
               │                                   │
               ▼                                   ▼
┌─────────────────────────┐         ┌─────────────────────────┐
│   Conversation Storage  │         │      LLM Provider       │
│   (PostgreSQL/Memory)   │         │  (OpenAI/Ollama/etc)    │
└─────────────────────────┘         └─────────────────────────┘
```

### Component Hierarchy

```
DynaBot (Orchestrator)
├── AsyncLLMProvider (LLM Interface)
├── ProviderRegistry (All LLM/Embedding Providers)
│   ├── "main" → Primary LLM
│   ├── "extraction" → Schema Extraction LLM
│   ├── "memory_embedding" → VectorMemory Embeddings
│   ├── "summary_llm" → SummaryMemory LLM
│   └── "kb_embedding" → KnowledgeBase Embeddings
├── AsyncPromptBuilder (Prompt Management)
├── DataknobsConversationStorage (Storage)
│   └── Database Backend (PostgreSQL/Memory)
├── ToolRegistry (Tool Management)
│   └── Tools[] (Individual Tools)
├── Memory (Context Management)
│   ├── BufferMemory
│   └── VectorMemory
├── KnowledgeBase (RAG)
│   ├── VectorStore
│   └── EmbeddingProvider
├── ReasoningStrategy (Multi-Step Reasoning)
│   ├── SimpleReasoning
│   ├── ReActReasoning
│   ├── GroundedReasoning
│   ├── HybridReasoning
│   └── WizardReasoning (implements StreamingPhasedProtocol)
└── Middleware[] (Request/Response Processing)
```

---

## Core Components

### 1. DynaBot (Orchestrator)

**Responsibility**: Orchestrates all components and manages the message processing pipeline.

**Key Methods**:
- `from_config()`: Creates bot from configuration
- `chat()`: Processes user messages
- `stream_chat()`: Streams responses token-by-token
- `undo_last_turn()`: Undoes the last turn (user message + bot response), rolling back memory, wizard state, and banks
- `rewind_to_turn()`: Rewinds to a specific turn number by calling `undo_last_turn()` repeatedly
- `_get_or_create_conversation()`: Manages conversation lifecycle
- `_build_message_with_context()`: Augments messages with context

**State Management**:
- Stateless per request
- Caches ConversationManager instances per conversation_id (optionally bounded
  as an access-ordered LRU via `max_cached_conversations`; unbounded by default)
- Maintains per-conversation turn checkpoints (`_turn_checkpoints`) for undo
  support (optionally tail-capped via `max_undo_checkpoints`; unbounded by
  default). See [Bounding Per-Conversation State](configuration.md#bounding-per-conversation-state).
- No shared mutable state between different conversations

**Concurrency**: Fully async, supports concurrent requests

### 2. AsyncLLMProvider

**Responsibility**: Abstraction over different LLM providers.

**Interface** (from dataknobs-llm):
```python
class AsyncLLMProvider(ABC):
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the provider."""

    @abstractmethod
    async def complete(
        self,
        messages: List[Dict],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        **kwargs
    ) -> Response:
        """Generate completion."""
```

**Implementations**:
- OllamaProvider
- OpenAIProvider
- AnthropicProvider
- HuggingFaceProvider
- BedrockProvider

### 3. ConversationStorage

**Responsibility**: Persistent storage for conversation history.

**Interface** (from dataknobs-llm):
```python
class ConversationStorage(ABC):
    @abstractmethod
    async def save_conversation(self, state: ConversationState) -> None: ...

    @abstractmethod
    async def load_conversation(self, conversation_id: str) -> ConversationState | None: ...

    @abstractmethod
    async def delete_conversation(self, conversation_id: str) -> bool: ...

    @abstractmethod
    async def list_conversations(self, ...) -> list[ConversationState]: ...

    @abstractmethod
    async def search_conversations(self, ...) -> list[ConversationState]: ...

    @abstractmethod
    async def delete_conversations(self, ...) -> list[str]: ...
```

**Default implementation**: `DataknobsConversationStorage` wraps any dataknobs
`AsyncDatabase` backend (memory, SQLite, PostgreSQL, S3, etc.).

**Pluggable**: Custom implementations can be provided via the `storage_class`
config key. The async `create(config)` classmethod is required and checked at
load; implementing `ConversationStorage` is expected but not gated, so a
duck-typed class is accepted.

**Backends** (via default DataknobsConversationStorage):
- Memory (in-process dictionary)
- SQLite, PostgreSQL, Elasticsearch, S3, DuckDB, File

### 4. Memory

**Responsibility**: Manage conversation context beyond raw history.

**Types**:

**BufferMemory** (Sliding Window):
```
Messages: [M1, M2, M3, M4, M5, M6, M7, M8, M9, M10]
          └────────────── Window (max=10) ────────────┘
New message comes in → M1 is evicted
```

**SummaryMemory** (Summarize + Recent Window):
Combines a running summary of older messages with a recent message window.
Supports `pop_messages()` only for messages still in the recent window.

**VectorMemory** (Semantic Search):
```
Query: "What did we discuss about pricing?"
          ↓ Embedding
    [0.23, 0.41, ..., 0.87] (384-dim vector)
          ↓ Similarity Search
    Top K similar messages from history
```

**Undo Support** (`pop_messages()`):
All memory types define `pop_messages(count)` for conversation undo. BufferMemory
and SummaryMemory implement it; VectorMemory raises `NotImplementedError` because
vector-indexed messages cannot be selectively removed.

### 5. KnowledgeBase (RAG)

**Responsibility**: Retrieval Augmented Generation with document search.

**Architecture**:
```
Documents
    ↓ Chunking
Document Chunks
    ↓ Embedding
Vectors → VectorStore
              ↓ Query
          Retrieved Context
              ↓
          LLM + Context
```

**Components**:
- Document loader
- Text chunker
- Embedding provider
- Vector store
- Retrieval mechanism

### 6. ReasoningStrategy

**Responsibility**: Multi-step reasoning for complex tasks.

DynaBot supports two execution paths for strategies:

**Single-call path** (default): DynaBot calls `generate()`, then runs its
own tool execution loop on any `tool_calls` in the response. Used by
Simple, Grounded, and Hybrid strategies.

**Phased path** (`PhasedReasoningProtocol`): DynaBot calls `begin_turn()` →
`process_input()` → [tool execution] → `finalize_turn()`, enabling tool
results to be reflected in strategy state before it is saved. Used by
WizardReasoning (single iteration) and ReActReasoning (iterative — loops
`process_input` until the LLM stops requesting tools). DynaBot detects
phased support automatically via `isinstance` check.

**Streaming phased path** (`StreamingPhasedProtocol`): Extends the phased
path with `stream_finalize_turn()`, yielding `LLMStreamResponse` chunks
instead of returning a complete response. `stream_chat()` checks for this
protocol first, falling back to single-chunk wrapping for non-streaming
phased strategies. `begin_turn` and `process_input` remain non-streaming.

**ReAct Phased Flow** (implements both `PhasedReasoningProtocol` and
`StreamingPhasedProtocol`):
```
begin_turn    → clear state, build extra_context, check for tools
LOOP:
  process_input → one LLM call (iterate=True, needs_tool_execution=True)
                → [DynaBot executes tools — middleware fires per-tool!]
                → loop back to process_input
  (until: no tool_calls, max iterations, duplicate detection, or a
   truncated tool call)
finalize_turn         → return stored response or final synthesis call
stream_finalize_turn  → yield stored response as chunk or stream synthesis
```

When the loop ends abnormally (duplicate detection, max iterations, a
DynaBot-level `tool_loop_timeout`, or a **truncated tool call**) with an
unexecuted tool call, the assistant `tool_use` would otherwise be left in
history with no following `tool_result` — which some providers (notably
Anthropic) reject. Before the synthesis call,
`finalize_turn`/`stream_finalize_turn` pair any such orphan `tool_use` with a
synthetic `tool_result` (`_pair_orphan_tool_calls`), so the re-sent history is
structurally valid on every backend.

A **truncated tool call** is the provider cutting generation off at the token
budget mid-`tool_use` (surfaced as `LLMResponse.truncated`; Anthropic
`stop_reason == "max_tokens"`, OpenAI `finish_reason == "length"`). The
arguments are incomplete, so the loop treats the turn as terminal and does
**not** execute the call — feeding a partial call to the tool would surface a
masked "argument required" error, and the model would otherwise retry the
identical oversized call until the duplicate-breaker fires. The turn is
abandoned like a duplicate break, and a final answer is synthesized without
tools.

**Wizard Phased Flow**:
```
begin_turn    → restore state, handle navigation/amendments
process_input → extract data, validate, handle collection modes
              → build ToolCallSpec list from tool_result_mapping config
              → [DynaBot tool execution when needs_tool_execution=True]
finalize_turn → apply tool result mapping into wizard_state.data
              → FSM transition (conditions can check tool-populated keys)
              → response generation, save state
```

### 7. ToolRegistry

**Responsibility**: Manage available tools and route tool calls.

**Operations**:
- Register tools
- Get tool by name
- List available tools
- Generate tool schemas for LLM

**Tool Loading**:
```python
# Direct instantiation
tool = CalculatorTool(precision=2)
registry.register(tool)

# From configuration
tool = _resolve_tool(config)
registry.register(tool)
```

### 8. Middleware

**Responsibility**: Cross-cutting concerns (logging, auth, metrics).

**Pipeline**:
```
Request
  ↓
Middleware 1 (before)
  ↓
Middleware 2 (before)
  ↓
Core Processing
  ↓
Middleware 2 (after)
  ↓
Middleware 1 (after)
  ↓
Response
```

### 9. Provider Registry

**Responsibility**: Central catalog of all LLM and embedding providers used by a bot instance.

DynaBot creates multiple providers across subsystems (primary LLM, extraction,
memory embedding, summary LLM, knowledge base embedding).  Without the registry,
these providers are scattered across private attributes with no way to enumerate
them — making comprehensive shutdown, cost tracking, and test injection fragile.

**Role Constants** (importable from `dataknobs_bots.bot.base`):

| Constant | Role | Subsystem |
|----------|------|-----------|
| `PROVIDER_ROLE_MAIN` | `"main"` | Primary LLM (`bot.llm`) |
| `PROVIDER_ROLE_EXTRACTION` | `"extraction"` | Schema extraction (wizard reasoning) |
| `PROVIDER_ROLE_MEMORY_EMBEDDING` | `"memory_embedding"` | VectorMemory embedding provider |
| `PROVIDER_ROLE_SUMMARY_LLM` | `"summary_llm"` | SummaryMemory dedicated LLM |
| `PROVIDER_ROLE_KB_EMBEDDING` | `"kb_embedding"` | KnowledgeBase embedding provider |

**Key Methods**:

```python
# Register a subsystem provider
bot.register_provider("memory_embedding", embedding_provider)

# Retrieve by role
provider = bot.get_provider("extraction")

# Enumerate all providers (always includes "main")
for role, provider in bot.all_providers.items():
    print(f"{role}: {provider}")
```

**Automatic Registration**: When using `DynaBot.from_config()`, subsystem providers
are automatically discovered and registered.  No manual registration is needed for
standard configurations.

**Ownership-gated Shutdown**: `bot.close()` closes the subsystems the bot
*owns* — the knowledge base, memory, reasoning strategy, and conversation
storage built from the bot's config, plus the main LLM provider when the
bot built it. Each subsystem in turn closes the providers and backing
resources it owns (the provider registry is a catalog for observability,
not a lifecycle owner). Collaborators handed to the bot pre-built — via
`DynaBot.from_components(...)`, the `DynaBot(llm=...)` constructor, or a
provider passed to `from_config(config, llm=...)` — are caller-owned and
left open. This lets several bots share one knowledge base or storage
backend: closing one bot never tears down a collaborator the others still
depend on.

**Testing**: `inject_providers()` accepts `**role_providers` kwargs for injecting
providers by role:

```python
from dataknobs_bots.testing import inject_providers

inject_providers(bot, main_provider=echo, memory_embedding=embed_echo)
```

---

## Data Flow

### Message Processing Flow

```
1. Client sends message
       ↓
2. Create/Resume BotContext
       ↓
3. Middleware (before_message)
       ↓
4. Build context from Memory + Knowledge Base
       ↓
5. Add augmented message to conversation
       ↓
6. Generate response (with or without reasoning)
       ├─ Without reasoning: Direct LLM call
       └─ With reasoning: ReAct loop with tools
       ↓
7. Update Memory with response
       ↓
8. Middleware (after_message)
       ↓
9. Return response to client
```

### Detailed Flow with Components

```
┌──────────┐
│  Client  │
└────┬─────┘
     │ message, context
     ▼
┌─────────────────────────────────────┐
│ DynaBot.chat()                      │
├─────────────────────────────────────┤
│ 1. Apply middleware (before)        │
│    • Logging                        │
│    • Authentication                 │
│    • Rate limiting                  │
└────┬────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────┐
│ _build_message_with_context()       │
├─────────────────────────────────────┤
│ 2. Query KnowledgeBase              │
│    message → [relevant docs]        │
│                                     │
│ 3. Query Memory                     │
│    message → [relevant history]     │
│                                     │
│ 4. Augment message                  │
│    Context + History + Message      │
└────┬────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────┐
│ _get_or_create_conversation()       │
├─────────────────────────────────────┤
│ 5. Resume or create conversation    │
│    • Check cache                    │
│    • Load from storage              │
│    • Create new if needed           │
└────┬────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────┐
│ manager.add_message()               │
├─────────────────────────────────────┤
│ 6. Add user message to history      │
└────┬────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────┐
│ Generate Response                   │
├─────────────────────────────────────┤
│ If StreamingPhasedProtocol (stream):│
│   begin_turn → process_input →     │
│   [tool execution] →               │
│   stream_finalize_turn (chunks)    │
│ Elif PhasedReasoningProtocol:      │
│   ┌──────────────────────────────┐ │
│   │ strategy.begin_turn()        │ │
│   │ strategy.process_input()     │ │
│   │ [DynaBot tool execution]     │ │
│   │ strategy.finalize_turn()     │ │
│   └──────────────────────────────┘ │
│ Elif reasoning_strategy:            │
│   ┌──────────────────────────────┐ │
│   │ strategy.generate()          │ │
│   │ [DynaBot tool loop]          │ │
│   └──────────────────────────────┘ │
│ Else:                               │
│   ┌──────────────────────────────┐ │
│   │ manager.complete()           │ │
│   │ [DynaBot tool loop]          │ │
│   └──────────────────────────────┘ │
└────┬────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────┐
│ memory.add_message()                │
├─────────────────────────────────────┤
│ 7. Update memory with response      │
└────┬────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────┐
│ Middleware (after)                  │
├─────────────────────────────────────┤
│ 8. Post-processing                  │
│    • Logging                        │
│    • Metrics                        │
└────┬────────────────────────────────┘
     │
     ▼
┌──────────┐
│  Client  │
└──────────┘
```

---

## Multi-Tenancy

### Design

DynaBot supports multi-tenancy through **client_id** in BotContext:

```python
context = BotContext(
    conversation_id="conv-123",
    client_id="tenant-A",  # Tenant identifier
    user_id="user-456"
)
```

### Isolation

**Conversation Isolation**:
- Each conversation has unique `conversation_id`
- Conversations are isolated per `client_id`
- No data leakage between tenants

**Storage Partitioning**:
```sql
-- PostgreSQL schema
CREATE TABLE conversations (
    id VARCHAR PRIMARY KEY,
    client_id VARCHAR NOT NULL,  -- Tenant
    user_id VARCHAR,
    created_at TIMESTAMP,
    -- ... other fields
    INDEX idx_client_id (client_id)
);

CREATE TABLE messages (
    id VARCHAR PRIMARY KEY,
    conversation_id VARCHAR REFERENCES conversations(id),
    -- ... message fields
);
```

### Scaling Strategy

```
┌─────────────────────────────────────────────┐
│         Load Balancer                        │
└───┬────────────────┬────────────────┬────────┘
    │                │                │
    ▼                ▼                ▼
┌─────────┐      ┌─────────┐     ┌─────────┐
│ Bot     │      │ Bot     │     │ Bot     │
│ Instance│      │ Instance│     │ Instance│
│   #1    │      │   #2    │     │   #3    │
└────┬────┘      └────┬────┘     └────┬─────┘
     │                │                │
     └────────────────┴────────────────┘
                      │
                      ▼
         ┌────────────────────────┐
         │   Shared PostgreSQL    │
         │   Conversation Storage │
         └────────────────────────┘
```

**Characteristics**:
- Stateless bot instances
- Shared conversation storage
- Horizontal scaling
- No sticky sessions needed

---

## Scaling Considerations

### Vertical Scaling

**Memory Considerations**:
- ConversationManager cache grows with active conversations
- Vector memory requires more RAM than buffer memory
- Knowledge base vectors stored in memory (FAISS) or external (Pinecone)

**Recommendations**:
- Implement cache eviction for inactive conversations
- Use external vector stores for large knowledge bases
- Monitor memory usage and set limits

### Horizontal Scaling

**Stateless Design**:
- No shared state between bot instances
- Each request is independent
- Easy to add more instances

**Connection Pooling**:
```yaml
conversation_storage:
  backend: postgres
  min_pool_size: 5       # Connections held open per instance
  max_pool_size: 20      # Ceiling per instance
```

**Load Distribution**:
- Round-robin or least-connections
- No session affinity needed
- Geographic distribution possible

### Database Scaling

**PostgreSQL Optimization**:
- Index on `client_id`, `conversation_id`
- Partition by `client_id` for large tenants
- Read replicas for high read loads
- Connection pooling

**Schema Design**:
```sql
-- Partitioning example
CREATE TABLE messages (
    id VARCHAR PRIMARY KEY,
    conversation_id VARCHAR,
    client_id VARCHAR,
    created_at TIMESTAMP,
    -- ... fields
) PARTITION BY HASH (client_id);

CREATE TABLE messages_p0 PARTITION OF messages
    FOR VALUES WITH (MODULUS 4, REMAINDER 0);
-- ... create p1, p2, p3
```

---

## Design Patterns

### 1. Factory Pattern

**Used for**: Creating components from configuration

```python
# LLM Provider Factory
llm = LLMProviderFactory(is_async=True).create(llm_config)

# Database Factory
backend = AsyncDatabaseFactory().create(**storage_config)

# Memory Factory
memory = await create_memory_from_config(memory_config)
```

### 2. Strategy Pattern

**Used for**: Reasoning strategies

```python
class ReasoningStrategy(ABC):
    @abstractmethod
    async def generate(...) -> Any:
        pass

class SimpleReasoning(ReasoningStrategy):
    async def generate(...):
        # Single-call strategy

class WizardReasoning(ReasoningStrategy):
    # Implements StreamingPhasedProtocol (extends PhasedReasoningProtocol)
    async def begin_turn(...) -> TurnHandle: ...
    async def process_input(handle) -> ProcessResult: ...
    async def finalize_turn(handle, tool_results) -> Any: ...
    async def stream_finalize_turn(handle, tool_results) -> AsyncIterator: ...
    async def generate(...):
        # Backward-compatible wrapper calling phases
```

### 3. Registry Pattern

**Used for**: Tool management

```python
class ToolRegistry:
    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        return self._tools[name]
```

### 4. Builder Pattern

**Used for**: Prompt construction

```python
prompt_builder = AsyncPromptBuilder(library)
prompt = await prompt_builder.build(
    prompt_name="system_prompt",
    variables={"user_name": "Alice"}
)
```

### 5. Middleware Pattern

**Used for**: Cross-cutting concerns

```python
for middleware in self.middleware:
    if hasattr(middleware, "before_message"):
        await middleware.before_message(message, context)

# ... core processing ...

for middleware in self.middleware:
    if hasattr(middleware, "after_message"):
        await middleware.after_message(response, context)
```

### 6. Dependency Injection

**Used for**: Component composition

```python
bot = DynaBot(
    llm=llm_provider,
    prompt_builder=prompt_builder,
    conversation_storage=storage,
    tool_registry=tools,
    memory=memory,
    knowledge_base=kb,
    reasoning_strategy=reasoning
)
```

---

## Integration Points

### DataKnobs Ecosystem

```
dataknobs-bots (This Package)
    ↓ depends on
┌─────────────────────────┬──────────────────┬──────────────────┐
│   dataknobs-llm         │ dataknobs-data   │ dataknobs-config │
│   • LLM providers       │ • DB backends    │ • Config system  │
│   • Tools interface     │ • Storage        │ • XRef resolution│
│   • Conversations       │ • Async DB       │                  │
└─────────────────────────┴──────────────────┴──────────────────┘
                    ↓
         dataknobs-xization
         • Type conversions
         • Data transformations
```

### External Services

**LLM Providers**:
- OpenAI API
- Anthropic API
- Azure OpenAI (through the `openai` provider)
- Ollama (local)

**Vector Stores**:
- FAISS (local)
- Pinecone (cloud)
- Chroma (local/cloud)
- Weaviate (cloud)

**Databases**:
- PostgreSQL
- In-memory (development)

---

## Performance Characteristics

### Latency Breakdown

**Typical Request Latency**:
```
Total: ~500-2000ms
├── Memory query: 10-50ms
├── Knowledge base query: 50-200ms
├── LLM generation: 400-1500ms
└── Storage operations: 20-100ms
```

**Optimization Strategies**:
1. **Parallel Queries**: Memory and KB queries in parallel
2. **Caching**: Cache conversation managers
3. **Connection Pooling**: Reduce DB connection overhead
4. **Local LLM**: Use Ollama for lower latency

### Throughput

**Factors**:
- LLM provider rate limits
- Database connection pool size
- Memory usage per conversation
- Vector search performance

**Typical Throughput** (with OpenAI GPT-4):
- ~10-20 requests/second per instance
- Limited by LLM API rate limits
- Horizontal scaling increases total throughput

### Resource Usage

**Memory** (per active conversation):
- Minimal: ~1-5 MB (buffer memory)
- Moderate: ~10-50 MB (vector memory)
- High: ~100+ MB (with large KB)

**CPU**:
- Low during idle
- Moderate during LLM calls (async waiting)
- High during local embeddings or vector search

**Network**:
- Dependent on LLM provider
- ~1-10 KB request + ~1-50 KB response

---

## See Also

- [API Reference](https://kbs-labs.github.io/dataknobs/packages/bots/api/reference/) - Complete API documentation
- [Configuration Reference](configuration.md) - Configuration options
- [User Guide](user-guide.md) - Usage tutorials
- [Tools Development](tools.md) - Creating custom tools
- [Examples](https://kbs-labs.github.io/dataknobs/packages/bots/examples/) - Working examples
