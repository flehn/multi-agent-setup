# Multi-Agent Architecture & Strands SDK Guide

This repository maps your architecture diagram directly onto clean, production-ready **Strands Agents SDK** abstractions so you can study the **Agent Loop**, customize every stage with **Hooks / Middleware / Plugins**, plug in **Databases & RAG**, and scale seamlessly across **AWS**, **GCP**, or **Docker**.

---

## 1. Mapping Your Architecture Diagram to Strands SDK

```
Request
  │
  ▼
Main Agent (main_orchestrator)
  ├── BeforeInvocationEvent ──► MessageAddedEvent
  │
  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Main Agent Loop                                                     │
  │                                                                     │
  │  BeforeModelCallEvent                                               │
  │     └── InvokeModelStage.Input  (ContextInjector / MemoryManager)   │
  │         └── Model.stream()      (Bedrock / Vertex / Scripted /      │
  │         └── InvokeModelStage.Output       ModelRouter)              │
  │  AfterModelCallEvent ──► MessageAddedEvent                          │
  │                                                                     │
  │  [toolUse?] ── No ──► Stop_Loop? (end_turn / limits / cancel)       │
  │     │                                                               │
  │    Yes                                                              │
  │     ▼                                                               │
  │  BeforeToolsEvent                                                   │
  │     └── For each requested tool (including Specialized Subagents):  │
  │           BeforeToolCallEvent                                       │
  │              └── ExecuteToolStage (Wrap timing -> tool / subagent)  │
  │           AfterToolCallEvent                                        │
  │  AfterToolsEvent ──► MessageAddedEvent                              │
  │     │                                                               │
  │     └── Loop back to BeforeModelCallEvent                           │
  └─────────────────────────────────────────────────────────────────────┘
  │
  ▼
AfterInvocationEvent ──► Final Answer + SharedWorkingMemory + Loop Trace
```

### Hooks vs. Middleware vs. Plugins vs. ModelRouter

A common question when reading Strands docs is where each extension point sits:

1. **Hooks (`Plugin` + `@hook` / `HookProvider`)** — implemented in [hooks.py](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/loop/hooks.py):
   - Wrap the **outside** of each stage (`BeforeInvocationEvent`, `MessageAddedEvent`, `BeforeModelCallEvent`, `AfterModelCallEvent`, `BeforeToolsEvent`, `BeforeToolCallEvent`, `AfterToolCallEvent`, `AfterToolsEvent`, `AfterInvocationEvent`).
   - Best for **observability**, **policy gating / cancelling** (`event.cancel_tool = ...`), **retry flags** (`event.retry = True`), and **tool call quotas** (`ToolQuotaHook`).
2. **Middleware (`InvokeModelStage`, `ExecuteToolStage`)** — implemented in [middleware.py](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/loop/middleware.py):
   - Sits **inside** hooks around each individual model call or tool call (`Input -> Wrap -> Model/Tool -> Output`).
   - Uses **immutable transforms** (`context.replace(system_prompt=...)`) so one model call gets request metadata without mutating `agent.system_prompt` permanently.
   - `Wrap` handlers are async generators `(context, next_fn)` that time execution, implement caching/short-circuiting, or catch transient errors per attempt.
3. **Plugins (`ContextInjector`, `MemoryManager`)** — wired in [wiring.py](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/rag/wiring.py):
   - Bundle hooks, tools, and `InvokeModelStage.Input` injection cleanly into reusable components.
4. **Model Routing (`ModelRouter`)** — wired in [factory.py](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/models/factory.py):
   - `ModelRouter` wraps stateless `Model` candidates (`RoutingCandidate`) and passes as `Agent(model=router)` — **not** in `plugins=[...]`.
   - Set `MAS_FALLBACK_MODEL_ID` to enable automatic failover when the primary model throttles (`429`).

---

## 2. Three Memory & Data Tiers (Plugging In Databases)

Your diagram separates **Shared InSession Memory** from **LongTerm Memory (NoSQL Database)**. In Strands, this maps cleanly to three distinct tiers:

| Tier | Scope | Strands Mechanism | Where in Repo | Production Backends |
|---|---|---|---|---|
| **1. Shared In-Session Working Memory** | Single request across Main Agent + Subagents | `invocation_state["working_memory"]` + `@tool(context=True)` | [working_memory.py](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/loop/working_memory.py) | Ephemeral RAM (per request) |
| **2. Session & State DB** | Multi-turn conversation history + `agent.state` | `SnapshotSessionManager` + 4-method `Storage` protocol | [sqlite_storage.py](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/persistence/sqlite_storage.py) | `S3Storage`, DynamoDB (`strands-dynamodb-storage`), Firestore, Redis, PostgreSQL |
| **3. Long-Term Memory & RAG** | Cross-session user facts + external knowledge | `MemoryManager` + `MemoryStore` (`search`, `add`) | [store.py](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/rag/store.py) | Bedrock Knowledge Bases, AgentCore Memory, pgvector, Qdrant, MongoDB Atlas |

### How to Plug In DynamoDB, Firestore, or PostgreSQL

Every Strands persistence feature (`SnapshotSessionManager`, `ContextOffloader`, `ScopedUserMemoryStore`) talks only to the 4 async methods of `strands.storage.Storage`:

```python
class YourCloudStorage:
    async def write(self, key: str, data: bytes) -> None: ...
    async def read(self, key: str) -> bytes | None: ...
    async def delete(self, key: str) -> None: ...
    async def list(self, query: str) -> list[str]: ...
```

- **AWS DynamoDB**: Use `PK = key` (or split prefix/key into `PK`/`SK` for fast prefix `Query`), `payload = Binary(data)`. Or install `strands-dynamodb-storage`.
- **GCP Firestore**: Store documents under a collection with normalized key IDs and `payload: bytes`, using prefix range queries (`>= prefix`, `< prefix + '\uf8ff'`) for `list()`.
- **Domain Databases** (structured business data queried by subagents): Keep them behind a clean async repository interface like `DomainRepository` in [domain_db.py](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/persistence/domain_db.py) so swapping SQLite for Cloud SQL (PostgreSQL) or DynamoDB requires changing only the repository class.

---

## 3. Two Ways to Plug In RAG (`MAS_RAG_MODE`)

This codebase implements **both** RAG integration styles so you can toggle `MAS_RAG_MODE=tool | inject | hybrid`:

1. **`tool` (Agentic RAG)** — `build_rag_search_tool()` exposes `search_knowledge_base(query)` as a Strands `@tool`:
   - **Pros**: Zero wasted context tokens when a query doesn't need docs; the LLM can rewrite queries and retrieve multiple times.
   - **Cons**: Costs +1 model round-trip (`ExecuteToolStage` -> second `InvokeModelStage`) on queries that need docs.
2. **`inject` (Pre-Model Context Injection)** — `build_rag_context_injector()` uses Strands' `ContextInjector` plugin (or `MemoryManager`) to search before `InvokeModelStage`:
   - **Pros**: Saves an entire LLM round-trip (lower latency and cost under high user load).
   - **Cons**: Runs retrieval on every fresh user turn using the raw user message before query rewriting.
3. **`hybrid` (Default)** — Injects baseline `<knowledge_context>` automatically AND keeps `search_knowledge_base` available if the specialist needs deeper follow-up lookups.

To upgrade from `LocalHybridEmbedder` to production embeddings, implement the 1-method `Embedder` protocol (`embed(text: str) -> list[float]`) backed by Bedrock Titan Embeddings or Vertex AI `text-embedding-005`, or implement `MemoryStore.search()` directly against Bedrock Knowledge Bases / Vertex AI Vector Search / pgvector.

---

## 4. Adding & Removing Subagents Cleanly

Adding a 3rd, 4th, or 10th specialist requires **zero changes** to `orchestrator.py`:

```python
from multi_agent_setup.agents.registry import SubagentSpec

factory.registry.register(
    SubagentSpec(
        name="billing_specialist",
        description="Resolves invoices, refunds, and subscription tiers.",
        routing_hint="Billing, invoices, refunds, or subscription questions.",
        system_prompt="You are billing_specialist...",
        tools_builder=lambda ctx: [...],
        delegate=False,  # Set True to return specialist output directly without re-synthesis
    )
)
```

- Removing an agent is a single `factory.registry.unregister("billing_specialist")` or changing `MAS_ENABLED_SUBAGENTS`.
- Note on `limits`: Strands' `limits` passed to `orchestrator.invoke_async()` count only the orchestrator's own model turns/tokens. Our `SubagentRegistry` wrapper explicitly forwards `limits`, `invocation_state`, and `cancel_signal` into `subagent.invoke_async(...)` so every specialist is independently bounded and cancellable.

---

## 5. Scaling for High User Load on AWS & GCP

1. **Never share one `Agent` instance across concurrent requests**:
   - Strands `Agent` holds mutable message history and defaults to `ConcurrentInvocationMode.THROW`.
   - `AgentSystemFactory` keeps stateless/pooled singletons (`Storage`, `DomainRepository`, `VectorKnowledgeStore`, `ModelProviderFactory`, `SubagentRegistry`) at process scope, and builds fresh lightweight `Agent` instances per request (`user_id:session_id`).
2. **Enforce 4 independent safety boundaries**:
   - Turn limit (`MAS_ORCHESTRATOR_MAX_TURNS`, `MAS_SUBAGENT_MAX_TURNS`)
   - Token budget (`MAS_MAX_TOTAL_TOKENS`)
   - Tool execution quota (`ToolQuotaHook`, `MAS_MAX_TOOL_CALLS_PER_INVOCATION`)
   - Wall-clock timeout + client-disconnect `cancel_signal` (`MAS_REQUEST_TIMEOUT_SECONDS` and FastAPI disconnect watcher)
3. **Deploying to AWS**:
   - **Amazon Bedrock AgentCore Runtime** or **ECS Fargate / EKS**: Run the `Dockerfile` (`uvicorn`), set `MAS_MODEL_PROVIDER=bedrock`, `MAS_ORCHESTRATOR_MODEL_ID=us.anthropic.claude-sonnet-4-20250514-v1:0`, `MAS_FALLBACK_MODEL_ID=...`, `MAS_STORAGE_BACKEND=s3` (or DynamoDB).
4. **Deploying to GCP**:
   - **Cloud Run / GKE** + **Vertex AI**: Run the `Dockerfile` with `--concurrency 40+`, set `MAS_MODEL_PROVIDER=vertex`, `MAS_GCP_PROJECT=...`, `MAS_ORCHESTRATOR_MODEL_ID=gemini-2.5-pro`, `MAS_SUBAGENT_MODEL_ID=gemini-2.5-flash`.
   - Under high load, the **real bottleneck is LLM provider RPM/TPM quotas**, not Python asyncio — use a faster/cheaper model on subagents (`MAS_SUBAGENT_MODEL_ID`), enable prompt caching, and configure `ModelRouter` fallback across regions/models.
