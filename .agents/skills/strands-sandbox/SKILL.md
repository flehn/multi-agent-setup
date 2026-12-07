---
name: strands-sandbox
description: Add a pluggable Strands Sandbox (Docker, SSH, or custom PosixShellSandbox) to this multi-agent template so shell, file, and Python REPL tools run in isolated per-session environments instead of on the host.
---

# strands-sandbox

Use this skill when adding host-touching tools (`shell`, `read`, `write`, `edit`, `python_repl`) to any agent in this repo or when wiring an isolated execution backend for multi-tenant cloud deployments.

## Key rule
Every Strands `Agent` has a `sandbox`. Omitting `sandbox=` defaults to `NotASandboxLocalEnvironment`, which runs commands and file operations **directly on the host with no isolation**. Only sandbox-aware vended tools route through `agent.sandbox`; custom `@tool` functions bypass it unless they call `tool_context.agent.sandbox.<op>(...)`.

## Steps

1. **Add settings in `src/multi_agent_setup/config.py` and `.env.example`**
   - `sandbox_backend: Literal["none", "docker", "ssh"] = "none"` (`MAS_SANDBOX_BACKEND`)
   - Docker fields: `sandbox_docker_container: str | None = None`, `sandbox_docker_working_dir: str | None = None`, `sandbox_docker_user: str | None = None`
   - SSH fields: `sandbox_ssh_host: str | None = None`, `sandbox_ssh_working_dir: str = "/tmp"`, `sandbox_ssh_identity_file: str | None = None`, `sandbox_ssh_port: int = 22`

2. **Create `src/multi_agent_setup/sandbox/factory.py`**
   - Implement `create_sandbox(settings: Settings, *, session_id: str) -> Sandbox | None`:
     - `"none"` -> return `None` (host default; only safe when no shell/file tools are registered or during trusted local dev).
     - `"docker"` -> return `DockerSandbox(container=..., working_dir=..., user=...)` from `strands.sandbox.docker`. For multi-tenant production, provision or resolve a **per-session container** rather than sharing one container across users.
     - `"ssh"` -> return `SshSandbox(host=..., working_dir=..., identity_file=..., port=...)` from `strands.sandbox.ssh`.
   - For custom cloud runtimes (microVM, Cloud Run job, AgentCore Code Interpreter), subclass `strands.sandbox.PosixShellSandbox` and implement `async def execute_streaming(...)`.

3. **Thread `sandbox` through `SubagentBuildContext` and `Agent` builders**
   - Add `sandbox: Sandbox | None = None` to `SubagentBuildContext` in `src/multi_agent_setup/agents/registry.py`.
   - Pass `sandbox=ctx.sandbox` into `Agent(...)` inside `SubagentRegistry._build_single_tool`.
   - Optionally accept a `sandbox_factory` in `AgentSystemFactory.__init__` (`src/multi_agent_setup/agents/orchestrator.py`) and construct the per-request sandbox in `build_orchestrator`.
   - Note: `DockerSandbox.get_tools()` auto-registers `sandbox_shell` and `sandbox_file_editor` unless a tool with the same name is already registered. If you pass `read`, `write`, `edit`, `shell` explicitly, keep tool names consistent.

4. **Route custom file/shell `@tool` functions through the sandbox (optional)**
   ```python
   from strands import ToolContext, tool

   @tool(context=True)
   async def read_workspace_file(tool_context: ToolContext, path: str) -> str:
       """Read a UTF-8 file from the agent's active sandbox."""
       return await tool_context.agent.sandbox.read_text(path)
   ```

5. **Verify**
   - Add unit tests in `tests/` using a lightweight `PosixShellSandbox` stub (no Docker daemon required in CI) asserting that `shell` / `read` calls route to the stub instead of the host.
   - Run `uv run ruff check src tests && uv run mypy src tests && uv run pytest -v`.
