---
name: strands-vended-plugins
description: Attach Strands SDK vended plugins (AgentSkills, Todos, ContextOffloader, ContextInjector, GoalLoop, SteeringHandler, GenAIPricesEstimator) to specialists or the orchestrator in this template.
---

# strands-vended-plugins

Use this skill when you want to extend agent loop behavior with Strands' pre-built plugins under `strands.vended_plugins` without writing custom hook boilerplate.

## Available vended plugins (`strands-agents==1.69.0`)

| Module | Key Exports | Purpose |
|---|---|---|
| `strands.vended_plugins.skills` | `AgentSkills`, `Skill` | Progressive disclosure of `SKILL.md` skills from disk or URLs |
| `strands.vended_plugins.todos` | `Todos`, `TodoItem` | Adds `todo_write` checklist tracking for multi-step tasks |
| `strands.vended_plugins.context_offloader` | `ContextOffloader`, `InMemoryStorage`, `S3Storage`, `FileStorage` | Offloads oversized tool outputs out of the prompt context |
| `strands.vended_plugins.context_injector` | `ContextInjector`, `InjectionTrigger` | Injects dynamic context blocks at chosen loop points |
| `strands.vended_plugins.goal` | `GoalLoop`, `Validator`, `JudgeConfig` | Iteratively refines output until a validator or LLM judge passes |
| `strands.vended_plugins.steering` | `SteeringHandler`, `LLMSteeringHandler`, `Proceed`, `Guide`, `Interrupt` | Policy-based steering or interruption of model/tool calls |
| `strands.vended_plugins.cost_estimator` | `GenAIPricesEstimator`, `CostEstimate` | Tracks estimated USD cost per model call (requires `strands-agents[cost-estimator]`) |

## Steps

1. **Install optional extras if needed**
   - Only `cost_estimator` needs an extra: add `strands-agents[cost-estimator]` to `pyproject.toml` and run `uv sync`.

2. **Attach to a specialist via `SubagentSpec.plugins_builder`**
   - In `src/multi_agent_setup/agents/specialists/<specialist>.py`, supply `plugins_builder`:
   ```python
   from strands.vended_plugins.skills import AgentSkills
   from strands.vended_plugins.todos import Todos

   plugins_builder=lambda _ctx: [
       Todos(),
       AgentSkills(skills=[".agents/skills"]),
   ],
   ```
   - `SubagentRegistry._build_single_tool` (`src/multi_agent_setup/agents/registry.py`) appends these alongside `AgentLoopTracerPlugin` and `DecisionLoopPlugin`.

3. **Or attach to the Main Orchestrator**
   - Append the plugin to `plugins: list[Plugin]` in `AgentSystemFactory.build_orchestrator` (`src/multi_agent_setup/agents/orchestrator.py`).
   - For `ContextOffloader` in cloud deployments, reuse a shared object store (e.g., `S3Storage`) rather than local container disk.

4. **Check interactions with existing loop layers**
   - `AgentLoopTracerPlugin` (`src/multi_agent_setup/loop/hooks.py`) traces lifecycle hooks and stays compatible with all vended plugins.
   - `DecisionLoopPlugin` (`src/multi_agent_setup/decisions/plugin.py`) hooks `BeforeModelCallEvent` and `AfterToolsEvent`; if you also attach `SteeringHandler` or `GoalLoop`, verify hook ordering and stop reasons in tests so two plugins don't conflict.
   - Avoid registering duplicate tool names (for example, `Todos()` registers `todo_write`).

5. **Verify**
   - Add a test in `tests/test_loop_and_limits.py` verifying the plugin initializes cleanly with `AgentSystemFactory`.
   - Run `uv run ruff check src tests && uv run mypy src tests && uv run pytest -v`.
