---
name: strands-vended-tools
description: Add pre-built Strands SDK vended tools (shell, read, write, edit, python_repl, http_request, web_fetch, mcp_router, a2a_client, notebook, handoff_to_user, stop, sleep) to specialists in this template.
---

# strands-vended-tools

Use this skill when adding built-in capabilities from `strands.vended_tools` to a specialist subagent or the orchestrator. Do **not** install the deprecated `strands-agents-tools` PyPI package.

## Tool selection guide

| Category | Tools / Factories | Optional Extra | Sandbox Required for Prod? |
|---|---|---|---|
| Machine & files | `shell`, `read`, `write`, `edit`, `python_repl` (and `make_*`) | None | **Yes** (see `strands-sandbox`) |
| HTTP & web | `http_request` / `make_http_request` | None | No (use allowlists/timeouts) |
| Web reading | `web_fetch` / `make_web_fetch` | `strands-agents[web-fetch]` | No |
| Dynamic MCP | `make_mcp_router(allowed_servers=...)` | None | No |
| Remote A2A | `make_a2a_client(allowed_endpoints=...)` | `strands-agents[a2a]` | No |
| Loop & HITL | `notebook`, `handoff_to_user`, `stop`, `sleep` (and `make_*`) | None | No |
| Multi-agent | `subagent`, `swarm`, `graph` (and `make_*`) | None | See `strands-swarm-graph` |

Avoid deprecated `file_editor` and `bash`; use `read`/`write`/`edit` and `shell`.

## Steps

1. **Add any required optional extra in `pyproject.toml`**
   - For `web_fetch`: add `strands-agents[web-fetch]` and run `uv sync`.
   - For `make_a2a_client`: add `strands-agents[a2a]` and run `uv sync`.

2. **Prefer `make_<tool>(...)` factories in production**
   - `make_http_request(...)`: pass a configured `httpx.AsyncClient` with explicit timeouts and auth/proxy policy.
   - `make_mcp_router(...)`: supply an explicit server allowlist so the model cannot connect to arbitrary URLs.
   - `make_a2a_client(allowed_endpoints=[...])`: restrict remote A2A endpoints to approved URLs.
   - `make_sleep(max_duration=...)` / `make_stop(...)`: bound pause durations and message sizes.

3. **Register tools on the right specialist**
   - Edit `tools_builder` in `src/multi_agent_setup/agents/specialists/task_agent.py` (or create a new specialist in `src/multi_agent_setup/agents/specialists/` and register it in `create_default_registry`).
   ```python
   from strands.vended_tools import handoff_to_user, make_http_request, notebook

   tools_builder=lambda ctx: [
       read_working_memory,
       write_working_memory,
       notebook,
       handoff_to_user,
       make_http_request(),
       *ctx.mcp_clients,
   ],
   ```
   - Keep the Main Orchestrator (`src/multi_agent_setup/agents/orchestrator.py`) focused on delegation unless a tool is strictly coordinator-level.

4. **Guard host-touching tools**
   - Never attach `shell`, `read`, `write`, `edit`, or `python_repl` to a multi-tenant agent without configuring an isolated `Sandbox` (use the `strands-sandbox` skill first).

5. **Verify**
   - Check tool registration and execution with `uv run ruff check src tests && uv run mypy src tests && uv run pytest -v`.
