# Multi-Agent Setup (Strands Agents SDK)

A clean, production-oriented, cloud-portable **multi-agent architecture** built on the **Strands Agents SDK** (`strands-agents`), designed to teach the internals of the **Agent Loop** while scaling smoothly to high concurrent user loads on **AWS**, **GCP**, or any **Docker** environment.

## Key Capabilities

- **1 Main Orchestrator + 2 Pluggable Subagents** (`knowledge_specialist` for RAG/docs, `operations_specialist` for operational DB telemetry), extensible via `SubagentRegistry` with zero edits to the orchestrator.
- **Full Agent Loop Observability & Control**:
  - Hooks (`AgentLoopTracerPlugin` + `ToolQuotaHook`) covering `BeforeInvocationEvent`, `MessageAddedEvent`, `BeforeModelCallEvent`, `AfterModelCallEvent`, `BeforeToolsEvent`, `BeforeToolCallEvent`, `AfterToolCallEvent`, `AfterToolsEvent`, and `AfterInvocationEvent`.
  - Middleware on `InvokeModelStage.Input` (immutable `context.replace()`) and `ExecuteToolStage` (per-tool latency timing).
- **3 Pluggable Memory & Storage Tiers**:
  1. **Shared In-Session Working Memory** (`invocation_state["working_memory"]`) shared between Main Agent and Subagents.
  2. **Session & State Persistence** (`SnapshotSessionManager` over `InMemoryStorage`, `LocalFileStorage`, `S3Storage`, or custom `SqliteDocumentStorage` implementing Strands' 4-method `Storage` protocol).
  3. **Long-Term Memory & RAG** (`VectorKnowledgeStore` + `ScopedUserMemoryStore`) supporting `tool` (Agentic RAG), `inject` (`ContextInjector`), and `hybrid` modes.
- **Cloud-Portable Model Factory**: Switch seamlessly between `scripted` (offline deterministic Strands `StreamEvent` model), `bedrock` (AWS Bedrock), `vertex` (GCP Vertex AI), and `gemini`, with optional `ModelRouter` fallback.
- **Strands MCP Ready**: Includes `.mcp.json` and `MCPClient` integration for `strands-agents-mcp-server`.

## Quickstart

```bash
# Install dependencies (Python 3.12 + uv)
uv sync --all-extras

# 1. Run the interactive 2-turn walkthrough (dual-agent delegation, RAG, DB, SQLite session restore, 3rd subagent registration)
uv run multi-agent-demo

# 2. Run a 50-request concurrency benchmark
uv run multi-agent-demo --benchmark 50

# 3. Verify Strands MCP client integration (discovers search_docs, fetch_doc, find_integrations)
uv run multi-agent-demo --verify-strands-mcp

# 4. Run the FastAPI HTTP service locally
uv run uvicorn multi_agent_setup.api.app:create_app --factory --reload --port 8080
```

## Project Layout

```text
src/multi_agent_setup/
├── config.py                 # MAS_* environment settings (Local / AWS / GCP)
├── cli.py                    # Educational walkthrough, benchmark, MCP check
├── api/app.py                # FastAPI ASGI service (/v1/chat, /v1/agents, /healthz)
├── loop/
│   ├── working_memory.py     # Shared In-Session Working Memory & TraceEntry board
│   ├── hooks.py              # AgentLoopTracerPlugin (9 events) & ToolQuotaHook
│   └── middleware.py         # InvokeModelStage.Input & ExecuteToolStage Wrap
├── models/
│   ├── scripted.py           # Deterministic Strands Model yielding real StreamEvents
│   └── factory.py            # Bedrock / Vertex AI / Gemini / Scripted + ModelRouter
├── persistence/
│   ├── sqlite_storage.py     # Custom 4-method Strands Storage backend (WAL mode)
│   ├── domain_db.py          # Pluggable DomainRepository (SQLite / InMemory)
│   └── factory.py            # Storage, SnapshotSessionManager & repo builders
├── rag/
│   ├── store.py              # VectorKnowledgeStore (RAG) & ScopedUserMemoryStore
│   └── wiring.py             # Agentic RAG tool, ContextInjector, and MemoryManager
├── mcp_integration/
│   └── strands_mcp.py        # Managed Strands MCPClient -> strands-agents-mcp-server
└── agents/
    ├── registry.py           # SubagentSpec & SubagentRegistry (add/remove at runtime)
    ├── orchestrator.py       # AgentSystemFactory (per-request isolated agents)
    └── specialists/
        ├── knowledge_specialist.py
        └── operations_specialist.py
```

See [docs/ARCHITECTURE.md](file:///home/antigravity/flehn/multi-agent-setup/docs/ARCHITECTURE.md) for the deep dive mapping your architecture diagram to Strands constructs, database/RAG pluggability, and AWS/GCP load-testing patterns.

## Testing & Quality Checks

```bash
uv run ruff check src tests
uv run mypy src tests
uv run pytest -v
```
