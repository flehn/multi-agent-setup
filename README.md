# Strands Multi-Agent Template (AWS & GCP)

A reusable, cloud-portable **Strands Agents SDK** (`strands-agents`) template for building scalable multi-agent systems with:

- **1 Main Orchestrator + N Pluggable Subagents** via `SubagentRegistry` (`agents-as-tools` + direct delegation).
- **Observable, Guarded Agent Loop** via lifecycle hooks (`AgentLoopTracerPlugin`, `ToolQuotaHook`), non-mutating middleware (`InvokeModelStage`, `ExecuteToolStage`), request-scoped `SharedWorkingMemory`, turn/token limits, and cooperative cancellation.
- **Optional Decision Models** running before model calls (`BeforeModelCallEvent`) and after tool calls (`AfterToolsEvent`), including Google's **`gemini-decision-1`** adapter (`GeminiDecisionModel`) and Strands' built-in decision providers + `ClassifierStrategy` model routing.
- **Cloud-Portable Storage & RAG/Memory** supporting AWS (`DynamoDBStorage`, `S3Storage`, Bedrock Knowledge Bases) and GCP (`FirestoreStorage`, Vertex AI RAG Engine), plus in-memory backends for fast local testing.
- **Included Agent Skills** under `.agents/skills/` for opting into additional Strands capabilities (Sandboxes, Vended Tools & Plugins, Swarms/Graphs, Self-Improving Agents, Stash, Evals Optimization, and Strands Harness).

---

## Use This Template

Click **Use this template → Create a new repository** on GitHub, or create a repo from the CLI:

```bash
gh repo create my-agent-app --template flehn/multi-agent-setup --clone
cd my-agent-app
```

Then customize it for your project:
1. **Rename the package**: rename `src/multi_agent_setup` and update package/script references in `pyproject.toml`.
2. **Add your domain tools & MCP servers**: define `@tool` functions in `src/<pkg>/tools/` and attach them in a specialist's `tools_builder` (e.g., `agents/specialists/task_agent.py`), or set `MAS_MCP_SERVER_URLS`.
3. **Add or remove specialists**: create `SubagentSpec` modules under `agents/specialists/` and register them in `create_default_registry()` (or filter via `MAS_ENABLED_SUBAGENTS`).
4. **Configure cloud & decision gates**: copy `.env.example` to `.env` and choose your model, storage, RAG/memory, and decision-model backends.

---

## Quickstart

```bash
# Install core + AWS + GCP + dev dependencies
uv sync --all-extras

# Configure provider & cloud backend variables
cp .env.example .env

# Run lint, type-check, and tests (uses generic stubs in tests/conftest.py; no live keys needed)
uv run ruff check src tests
uv run mypy src tests
uv run pytest -v

# Start the FastAPI ASGI service (/v1/chat, /v1/agents, /healthz)
uv run uvicorn multi_agent_setup.api.app:create_app --factory --host 0.0.0.0 --port 8080
```

Build a lean container image for a single cloud (or both):

```bash
# AWS-only or GCP-only image
docker build --build-arg CLOUD_EXTRAS=aws -t multi-agent-aws .
docker build --build-arg CLOUD_EXTRAS=gcp -t multi-agent-gcp .
```

---

## Cloud & Decision Model Matrix (`MAS_*` Environment Variables)

| Layer | AWS | GCP | In-Memory / Generic |
|---|---|---|---|
| **Models** | `MAS_MODEL_PROVIDER=bedrock` | `MAS_MODEL_PROVIDER=vertex` | `MAS_MODEL_PROVIDER=gemini` |
| **Decision Models** | `MAS_DECISION_PROVIDER=llm` or `sagemaker` | `MAS_DECISION_PROVIDER=gemini_decision` (`gemini-decision-1`) | `decisions_api` / `typesafe` / `none` |
| **Decision Gates** | `MAS_ENABLE_BEFORE_MODEL_DECISION=true` | `MAS_ENABLE_AFTER_TOOLS_DECISION=true` | `MAS_MODEL_ROUTING_STRATEGY=decision` |
| **Session Storage** | `MAS_STORAGE_BACKEND=dynamodb` (`DynamoDBStorage`) or `s3` | `MAS_STORAGE_BACKEND=firestore` (`FirestoreStorage`) | `MAS_STORAGE_BACKEND=memory` (`InMemoryStorage`) |
| **RAG / Knowledge** | `MAS_MEMORY_BACKEND=bedrock_kb` or `dynamodb` | `MAS_MEMORY_BACKEND=vertex_rag` | `MAS_MEMORY_BACKEND=storage` or `none` |
| **User Memory** | `MAS_USER_MEMORY_BACKEND=dynamodb` | `MAS_USER_MEMORY_BACKEND=storage` | `MAS_USER_MEMORY_BACKEND=none` |

See [.env.example](.env.example) for the complete list of configuration variables.

---

## Repository Structure

```text
.
├── .agents/skills/                    # 8 Agent Skills for extending this template with Strands features
├── .mcp.json                          # Strands documentation MCP server (uvx strands-agents-mcp-server)
├── Dockerfile                         # Parameterized multi-cloud container (ARG CLOUD_EXTRAS=aws,gcp)
├── SKILLS.md                          # Guide to remaining Strands capabilities & where they plug in
├── docs/ARCHITECTURE.md               # Agent Loop, Decision Models, Memory/RAG, and AWS/GCP scaling guide
├── src/multi_agent_setup/
│   ├── config.py                      # MAS_* environment settings
│   ├── api/app.py                     # FastAPI ASGI service (/v1/chat, /v1/agents, /healthz)
│   ├── loop/
│   │   ├── hooks.py                   # AgentLoopTracerPlugin (9 events) & ToolQuotaHook
│   │   ├── middleware.py              # Non-mutating InvokeModelStage & ExecuteToolStage telemetry
│   │   └── working_memory.py          # Request-scoped SharedWorkingMemory & TraceEntry
│   ├── decisions/
│   │   ├── gemini_decision.py         # Google gemini-decision-1 adapter for Strands DecisionModel
│   │   ├── plugin.py                  # DecisionLoopPlugin (BeforeModelCallEvent & AfterToolsEvent gates)
│   │   └── factory.py                 # Gemini Decision, LLM, Decisions API, TypeSafe, SageMaker builders
│   ├── models/factory.py              # BedrockModel, GeminiModel, ModelRouter (Fallback / Classifier)
│   ├── storage/
│   │   ├── firestore.py               # GCP Firestore implementation of Strands Storage
│   │   └── factory.py                 # Memory, DynamoDBStorage, FirestoreStorage, S3Storage
│   ├── memory/
│   │   ├── vertex_rag.py              # GCP Vertex AI RAG Engine MemoryStore
│   │   └── factory.py                 # Strands MemoryManager (Bedrock KB, Vertex RAG, DynamoDB, File)
│   ├── tools/mcp.py                   # Generic HTTP & stdio MCPClient helpers
│   └── agents/
│       ├── registry.py                # SubagentSpec & SubagentRegistry (add/remove specialists)
│       ├── orchestrator.py            # AgentSystemFactory (isolated per-request Agents)
│       └── specialists/
│           ├── retrieval_agent.py     # RAG / Memory retrieval specialist skeleton
│           └── task_agent.py          # Domain tool & MCP execution specialist skeleton
└── tests/                             # Loop, registry, decision-model, storage/memory, and concurrency tests
```

---

## Agent Skills for Optional Strands Capabilities

This repo includes 8 Agent Skills under `.agents/skills/` (compatible with `strands.vended_plugins.skills.AgentSkills` and coding agents) for adding capabilities not enabled by default. See [SKILLS.md](SKILLS.md) for the full overview.

| Skill | What It Helps You Add |
|---|---|
| [`strands-sandbox`](.agents/skills/strands-sandbox/SKILL.md) | Pluggable `DockerSandbox`, `SshSandbox`, or custom `PosixShellSandbox` isolation for shell/file/code tools |
| [`strands-vended-tools`](.agents/skills/strands-vended-tools/SKILL.md) | Pre-built SDK tools (`shell`, `read`, `write`, `edit`, `python_repl`, `http_request`, `web_fetch`, `mcp_router`, `a2a_client`, `notebook`, `handoff_to_user`, `stop`, `sleep`) |
| [`strands-vended-plugins`](.agents/skills/strands-vended-plugins/SKILL.md) | SDK plugins (`AgentSkills`, `Todos`, `ContextOffloader`, `ContextInjector`, `GoalLoop`, `SteeringHandler`, `GenAIPricesEstimator`) |
| [`strands-swarm-graph`](.agents/skills/strands-swarm-graph/SKILL.md) | Autonomous `Swarm` handoff teams and explicit `GraphBuilder` DAGs (developer-defined or model-defined) |
| [`strands-self-improving`](.agents/skills/strands-self-improving/SKILL.md) | Hot-reloaded tools, `Storage`-persisted dynamic prompts, cross-session memory, and ambient workers |
| [`strands-stash`](.agents/skills/strands-stash/SKILL.md) | `StrandsStash` stateful context workspace for single-tenant / per-session runtimes |
| [`strands-optimize`](.agents/skills/strands-optimize/SKILL.md) | Offline prompt/model/config optimization with `strands-evals optimize` (`@tunable` factories & quality guards) |
| [`strands-harness`](.agents/skills/strands-harness/SKILL.md) | Wrapping a pre-assembled `create_harness(...)` agent with explicit `builtin_tools` selection |

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Agent Loop lifecycle, Decision Models, Memory/RAG wiring, and AWS/GCP scaling patterns.
- [SKILLS.md](SKILLS.md) — Deep dive into the 8 optional Strands capabilities above and where each plugs into this template.
