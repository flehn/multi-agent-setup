---
name: strands-harness
description: Wrap a pre-assembled Strands Harness (`create_harness`) agent as a specialist or standalone agent, selecting or disabling built-in tools (`shell`, `read`, `write`, `edit`, `web_fetch`, `web_search`, `programmatic_tool_caller`, `subagent`) and built-in plugins.
---

# strands-harness

Use this skill when you want a pre-assembled, general-purpose coding or research specialist with Strands' benchmarked defaults (`create_harness`) instead of assembling every tool, plugin, and context manager manually via `Agent(...)`.

## What `create_harness` enables by default
- **Built-in tools (`builtin_tools`)**: `shell`, `read`, `write`, `edit`, `web_fetch`, `web_search`, `programmatic_tool_caller`, `subagent`.
- **Built-in plugins (`builtin_plugins`)**: `["environment"]` (injects platform, date, working directory, `AGENTS.md`).
- **Context & sessions**: automatic prompt caching, context offloading, file-based memory (`./.agent/memory`), session persistence (`./.agent/sessions`), and Agent Skills loading (`./.agent/skills`).

## Steps

1. **Install `strands-harness`**
   - Add `strands-harness` to `pyproject.toml` (e.g., under an optional `harness` extra) and run `uv sync`.

2. **Narrow `builtin_tools` and `builtin_plugins` explicitly**
   - Never leave all 8 built-in tools enabled in a multi-tenant service without a sandbox (`shell`, `read`, `write`, `edit` touch the host by default).
   - Pass a strict subset (or `[]` for none) and pass `instructions=` (which appends to the harness contract without replacing it):
   ```python
   from strands_harness import create_harness

   harness_agent = create_harness(
       instructions="You are a focused research specialist. Cite every source URL.",
       builtin_tools=["web_fetch", "web_search"],
       builtin_plugins=[],
       tools=[my_custom_tool],
   )
   ```
   - Tool names must be unique across `builtin_tools`, `tools`, and plugins; drop a built-in first if you want to reuse its name.

3. **Integrate into this template as a specialist**
   - Because `create_harness(...)` returns a standard Strands `Agent`, you can wrap it inside a `@tool(context=True)` in a new specialist under `src/multi_agent_setup/agents/specialists/` and register it in `SubagentRegistry`:
     - Pass `sandbox=...` whenever `shell`, `read`, `write`, or `edit` are enabled.
     - Disable local file sessions/memory (`memory=False`) when running statelessly on Cloud Run / ECS, or point them at durable per-session storage.

4. **Verify**
   - Confirm no tool-name collisions at construction time and verify isolation in `tests/`.
   - Run `uv run ruff check src tests && uv run mypy src tests && uv run pytest -v`.
