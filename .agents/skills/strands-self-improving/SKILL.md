---
name: strands-self-improving
description: Implement self-improving Strands agent capabilities (hot-reloaded tools, dynamic system prompts persisted in cloud Storage, cross-session memory, and ambient background loops) safely inside this template.
---

# strands-self-improving

Use this skill when building an agent that extends its own tools, updates its own system prompt, remembers across sessions, or runs background exploration (based on the Strands [Self-Improving Agent Workshop](https://strandsagents.com/examples/python/self-improving-agents/)).

## Safety rule
Never enable self-written tools (`load_tools_from_directory=True`) or self-modifying prompts on the shared multi-tenant FastAPI process without:
1. A **dedicated sandboxed specialist** (`strands-sandbox` skill),
2. **Cloud-persisted prompt storage** (`Storage` in DynamoDB/Firestore, not local container disk), and
3. **Evaluation gating** (`strands-optimize` skill) before promoting prompt/tool changes to production.

## Steps

1. **Cross-session self-learning (already wired in this template)**
   - Enable persistent user memory via `MAS_USER_MEMORY_BACKEND=dynamodb` (AWS) or `MAS_USER_MEMORY_BACKEND=storage` (GCP Firestore / S3) in `.env`.
   - To add Amazon Bedrock AgentCore Memory as a backend, add a new branch in `create_user_memory_manager` (`src/multi_agent_setup/memory/factory.py`).

2. **Dynamic self-modifying system prompt (cloud-safe)**
   - Create a `@tool(context=True)` in `src/multi_agent_setup/tools/prompt_store.py` that reads/writes versioned prompt text to `ctx.storage` under a key like `prompts/<agent_name>/active.txt` (plus a history key for rollback).
   - Load the active prompt from `Storage` when building the specialist inside `SubagentRegistry._build_single_tool` (falling back to `spec.system_prompt`).
   - Optionally gate prompt-write tool calls behind `DecisionLoopPlugin` or `handoff_to_user` approval.

3. **Self-extending tools (`load_tools_from_directory=True`)**
   - Strands `Agent(..., load_tools_from_directory=True)` hot-reloads `./tools/*.py` without restarting.
   - Isolate this strictly to a dedicated specialist running inside a per-session `Sandbox` (or single-tenant worker container) with a bounded workspace directory so generated Python code cannot execute arbitrary code inside the shared API pod.

4. **Ambient background exploration loop**
   - Run autonomous background jobs in a **separate worker process** (ECS scheduled task, Cloud Run job, or Amazon Bedrock AgentCore Runtime), not inside the FastAPI request handler.
   - Have the worker write structured findings into `Storage` or `MemoryManager` so the online orchestrator reads them on the next user turn.

5. **Verify**
   - Test prompt persistence/rollback against `InMemoryStorage` in `tests/`.
   - Run `uv run ruff check src tests && uv run mypy src tests && uv run pytest -v`.
