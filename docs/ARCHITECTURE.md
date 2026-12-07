# Architecture Guide: Strands Multi-Agent Template

This template implements a stateless-service, request-isolated **Strands Agents SDK** architecture designed for high concurrency across **AWS** (Bedrock, AgentCore, ECS/EKS, DynamoDB, S3, Bedrock Knowledge Bases, SageMaker) and **GCP** (Vertex AI, Cloud Run, GKE, Firestore, Vertex AI RAG Engine, Gemini Decisions API).

---

## 1. Agent Loop Lifecycle & Decision Model Gates

Each request runs inside a fresh orchestrator + specialist tree constructed by [`AgentSystemFactory`](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/agents/orchestrator.py):

```text
Request
  └── BeforeInvocationEvent ──► MessageAddedEvent
        └── BeforeModelCallEvent
              ├── [Optional DecisionLoopPlugin: BeforeModelDecision] ──(cancel)──► Stop
              └── InvokeModelStage (Start -> Model.stream() -> End)
                    └── AfterModelCallEvent ──► MessageAddedEvent
                          ├── [stop] ──► AfterInvocationEvent
                          └── [tool_use] ──► BeforeToolsEvent
                                               └── ExecuteToolStage (Tools / Subagents)
                                             AfterToolsEvent
                                               ├── [Optional DecisionLoopPlugin: AfterToolsDecision] ──(end_turn)──► AfterInvocationEvent
                                               └── MessageAddedEvent ──► next cycle
```

- **Hooks** ([hooks.py](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/loop/hooks.py)): [`AgentLoopTracerPlugin`](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/loop/hooks.py) observes all 9 lifecycle events; [`ToolQuotaHook`](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/loop/hooks.py) enforces per-invocation tool execution caps.
- **Decision Models** ([decisions/](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/decisions/factory.py)):
  - **Pre-Model Gate (`BeforeModelCallEvent`)**: [`DecisionLoopPlugin`](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/decisions/plugin.py) evaluates `decision_model.ask(...)` before calling the generative LLM (useful for policy gating, scope checks, or short-circuiting).
  - **Post-Tools Gate (`AfterToolsEvent`)**: evaluates `[*agent.messages, tool_results_message]` right after tool execution and can set `event.end_turn` to return immediately without paying for another generative model turn.
  - **Supported Decision Providers** (`MAS_DECISION_PROVIDER`):
    - `gemini_decision` ([`GeminiDecisionModel`](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/decisions/gemini_decision.py), default `gemini-decision-1` via `POST /v1beta/decisions`)
    - `llm` (Strands `LLMDecisionModel` using any Bedrock / Vertex / Gemini model)
    - `decisions_api` (`DecisionsAPIDecisionModel`)
    - `typesafe` (`TypeSafeDecisionModel`)
    - `sagemaker` (`SageMakerDecisionModel`)
  - **Model Routing**: Set `MAS_MODEL_ROUTING_STRATEGY=decision` alongside `MAS_FALLBACK_MODEL_ID` to route requests with Strands' `ClassifierStrategy(decision_model)` inside `ModelRouter`.
- **Middleware** ([middleware.py](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/loop/middleware.py)): Wrap handlers on `InvokeModelStage` and `ExecuteToolStage` measure per-call duration without mutating `system_prompt` (keeping Bedrock/Gemini prompt prefix caches intact).

---

## 2. Three Memory & Storage Tiers

1. **In-Session Working Memory** ([working_memory.py](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/loop/working_memory.py)):
   - Thread-safe [`SharedWorkingMemory`](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/loop/working_memory.py) inside `invocation_state["working_memory"]`, read/written via `read_working_memory` and `write_working_memory`.
2. **Session & State Storage** ([storage/](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/storage/factory.py)):
   - Wired through Strands' `SnapshotSessionManager` over the 4-method async `Storage` interface (`write`, `read`, `delete`, `list`):
     - **AWS**: `DynamoDBStorage` (`strands-dynamodb-storage`, optional S3 offload) or `S3Storage`.
     - **GCP**: [`FirestoreStorage`](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/storage/firestore.py) backed by `google.cloud.firestore.AsyncClient`.
     - **Ephemeral**: `InMemoryStorage`.
3. **Long-Term Memory & RAG** ([memory/](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/memory/factory.py)):
   - Configured natively through Strands' `MemoryManager` (`MAS_RAG_MODE=tool | inject | hybrid`):
     - `bedrock_kb`: Strands' built-in `BedrockKnowledgeBaseStore`.
     - `vertex_rag`: [`VertexRagMemoryStore`](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/memory/vertex_rag.py) calling Vertex AI RAG Engine `retrieveContexts`.
     - `dynamodb`: `DynamoDBMemoryStore` + `BedrockEmbedder`.
     - `storage`: Strands' built-in `FileMemoryStore` on top of the active `Storage` backend.

---

## 3. Adding or Removing Subagents

Define a [`SubagentSpec`](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/agents/registry.py) and register/unregister it in [`SubagentRegistry`](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/agents/registry.py) or toggle `MAS_ENABLED_SUBAGENTS`:
- `delegate=False` (default): invokes `await subagent.invoke_async(...)` forwarding `limits`, `invocation_state`, and `cancel_signal`.
- `delegate=True`: wraps via `subagent.as_tool(..., delegate=True)` to return specialist output straight to the caller without an extra orchestrator round-trip.
- Toggle `enable_before_model_decision` / `enable_after_tools_decision` per `SubagentSpec` (or globally via `MAS_APPLY_DECISIONS_TO_SUBAGENTS=true`).

---

## 4. Scaling & Concurrency Notes

- Strands `Agent` holds mutable `messages` (`ConcurrentInvocationMode.THROW`), so [`AgentSystemFactory`](file:///home/antigravity/flehn/multi-agent-setup/src/multi_agent_setup/agents/orchestrator.py) constructs isolated `Agent` instances per request while reusing stateless storage, model, decision, and MCP clients.
- Every request is bounded by four independent limits: `MAS_ORCHESTRATOR_MAX_TURNS` / `MAS_SUBAGENT_MAX_TURNS`, `MAS_MAX_TOTAL_TOKENS`, `MAS_MAX_TOOL_CALLS_PER_INVOCATION`, and `MAS_REQUEST_TIMEOUT_SECONDS` + FastAPI disconnect cancellation.
