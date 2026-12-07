# Strands Multi-Agent Template (AWS & GCP)

A clean, production-ready **Strands Agents SDK** project template for building scalable multi-agent systems with **1 Main Orchestrator + N Pluggable Subagents**, **Hooks & Middleware**, **Decision Models (Pre-Model & Post-Tools Gates)**, **DynamoDB / Firestore / S3 session persistence**, and **Bedrock Knowledge Bases / Vertex AI RAG Engine** integration.

## Quickstart

```bash
# Install core + AWS + GCP + dev dependencies
uv sync --all-extras

# Configure provider & cloud backend variables
cp .env.example .env

# Run unit & concurrency tests (uses generic test stubs in tests/conftest.py; no live keys needed)
uv run pytest -v

# Start the HTTP service
uv run uvicorn multi_agent_setup.api.app:create_app --factory --host 0.0.0.0 --port 8080
```

## Cloud & Decision Model Matrix (`MAS_*` Environment Variables)

| Layer | AWS | GCP | In-Memory / Generic |
|---|---|---|---|
| **Models** | `MAS_MODEL_PROVIDER=bedrock` | `MAS_MODEL_PROVIDER=vertex` | `MAS_MODEL_PROVIDER=gemini` |
| **Decision Models** | `MAS_DECISION_PROVIDER=llm` or `sagemaker` | `MAS_DECISION_PROVIDER=gemini_decision` (`gemini-decision-1`) | `decisions_api` / `typesafe` / `none` |
| **Session Storage** | `MAS_STORAGE_BACKEND=dynamodb` (`DynamoDBStorage`) or `s3` | `MAS_STORAGE_BACKEND=firestore` (`FirestoreStorage`) | `MAS_STORAGE_BACKEND=memory` (`InMemoryStorage`) |
| **RAG / Knowledge** | `MAS_MEMORY_BACKEND=bedrock_kb` or `dynamodb` | `MAS_MEMORY_BACKEND=vertex_rag` | `MAS_MEMORY_BACKEND=storage` or `none` |
| **User Memory** | `MAS_USER_MEMORY_BACKEND=dynamodb` | `MAS_USER_MEMORY_BACKEND=storage` | `MAS_USER_MEMORY_BACKEND=none` |

## Starting a New Project from This Template

1. **Rename package**: Rename `src/multi_agent_setup` and update `pyproject.toml`.
2. **Add domain tools / MCP servers**: Add `@tool` functions or configure `MAS_MCP_SERVER_URLS` in `src/<pkg>/agents/specialists/task_agent.py`, and add new specialist files registered in `create_default_registry()`.
3. **Configure cloud & decision gates**: Set `MAS_MODEL_PROVIDER`, `MAS_STORAGE_BACKEND`, `MAS_MEMORY_BACKEND`, and optionally `MAS_DECISION_PROVIDER` (`gemini_decision`, `llm`, `decisions_api`, `typesafe`, `sagemaker`) with `MAS_ENABLE_BEFORE_MODEL_DECISION` / `MAS_ENABLE_AFTER_TOOLS_DECISION`.

## Repository Structure

```text
src/multi_agent_setup/
├── config.py                      # MAS_* environment settings
├── api/app.py                     # FastAPI ASGI service (/v1/chat, /v1/agents, /healthz)
├── loop/
│   ├── hooks.py                   # AgentLoopTracerPlugin (9 events) & ToolQuotaHook
│   ├── middleware.py              # Non-mutating InvokeModelStage & ExecuteToolStage telemetry
│   └── working_memory.py          # Request-scoped SharedWorkingMemory & TraceEntry
├── decisions/
│   ├── gemini_decision.py         # Google gemini-decision-1 adapter for Strands DecisionModel
│   ├── plugin.py                  # DecisionLoopPlugin (BeforeModelCallEvent & AfterToolsEvent gates)
│   └── factory.py                 # Gemini Decision, LLM, Decisions API, TypeSafe, SageMaker builders
├── models/factory.py              # BedrockModel, GeminiModel, ModelRouter (Fallback / Classifier)
├── storage/
│   ├── firestore.py               # GCP Firestore implementation of Strands Storage
│   └── factory.py                 # Memory, DynamoDBStorage, FirestoreStorage, S3Storage
├── memory/
│   ├── vertex_rag.py              # GCP Vertex AI RAG Engine MemoryStore
│   └── factory.py                 # Strands MemoryManager (Bedrock KB, Vertex RAG, DynamoDB, File)
├── tools/mcp.py                   # Generic HTTP & stdio MCPClient helpers
└── agents/
    ├── registry.py                # SubagentSpec & SubagentRegistry (add/remove specialists)
    ├── orchestrator.py            # AgentSystemFactory (isolated per-request Agents)
    └── specialists/
        ├── retrieval_agent.py     # RAG / Memory retrieval specialist skeleton
        └── task_agent.py          # Domain tool & MCP execution specialist skeleton
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the Agent Loop, Decision Models, Memory/RAG, and AWS/GCP scaling guide.

See [SKILLS.md](SKILLS.md) for Strands capabilities not yet used here (sandbox, vended tools & plugins, Swarm/Graph, self-improving agents, Stash, and Evals optimization) and where each plugs into this template.
