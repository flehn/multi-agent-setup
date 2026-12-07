---
name: strands-stash
description: Connect a Strands Stash stateful context workspace (StrandsStash memory manager + file tools) to a specialist in single-tenant runtimes so large tool results, memory, and KBs stay outside the context window.
---

# strands-stash

Use this skill when an agent works across multiple context sources (AgentCore Memory, Bedrock KBs, web search, AWS Context, MCP servers), receives bulky tool outputs, or needs findings to survive compaction across turns.

## Deployment constraint (read first)
**Stash runs on single-tenant compute only** (a laptop, a dedicated per-session container, an Amazon Bedrock AgentCore Runtime session, or a Strands Box sandbox). **One shared Stash instance for many concurrent users is not supported.** Do not wire `StrandsStash` into the shared multi-tenant FastAPI process; use it only in single-tenant / per-session deployments.

## Steps

1. **Install prerequisites**
   - Ensure the `stash` CLI/daemon is installed on `PATH` (Linux or macOS).
   - Add `strands-stash-memory-manager` to `pyproject.toml` (for example under a `[project.optional-dependencies]` `stash` extra) and run `uv sync`.

2. **Create `stash.toml` and start the mount**
   ```toml
   version = 1
   mount_point = "/tmp/agent-context"

   [sources.incidents]
   kind = "agentcore-memory"
   arn = "arn:aws:bedrock-agentcore:us-east-1:123456789012:memory/your-memory-id"
   auth = { sigv4 = {} }
   write.trajectory.actor = "ops-agent"
   namespaces = ["/actor/ops-agent/*"]

   [extraction]
   enabled = true
   ```
   Create and verify the mount before starting the agent (using the same `HOME` or `STASH_DATA_ROOT` as the agent process):
   ```bash
   stash create ops --config stash.toml
   stash status ops   # wait for state: ready
   ```

3. **Add a `stash` backend option to `src/multi_agent_setup/config.py` and `memory/factory.py`**
   - Add `stash_config_path`, `stash_mount_name` to `Settings`.
   - In `create_knowledge_memory_manager` (or a specialist's `memory_manager_builder`), construct `StrandsStash`:
   ```python
   from stash_strands import StrandsStash

   memory_manager = StrandsStash(
       config_path=settings.stash_config_path,
       session_id=session_id,  # alphanumeric, '-', '_', max 100 chars
       mount_name=settings.stash_mount_name,
   )
   ```

4. **Pair with the `read` tool and ensure cleanup**
   - Add `read` from `strands.vended_tools` to the specialist's `tools_builder` so the agent can open files named by Stash search previews (`StrandsStash` already adds `search`, `status`, `save_note`, and `SOURCE__TOOL` MCP tools).
   - Call `agent.cleanup()` in a `finally` block (or on shutdown) to flush pending turns and close the Stash MCP client.

5. **Verify**
   - Compare one representative task with and without Stash to confirm the mount's `_sources/` overhead pays off for your workload.
   - Run `uv run ruff check src tests && uv run mypy src tests && uv run pytest -v`.
