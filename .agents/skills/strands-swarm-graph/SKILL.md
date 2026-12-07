---
name: strands-swarm-graph
description: Add Strands Swarm (autonomous handoff teams) or Graph (explicit DAG workflows) to this template, either as developer-defined specialists or as model-defined vended tools with axis policies.
---

# strands-swarm-graph

Use this skill when the default orchestrator-to-specialist pattern (`agents-as-tools`) is not enough and you need either autonomous peer handoffs (`Swarm`) or a deterministic multi-step pipeline (`GraphBuilder`).

## Choose the right pattern

- **Developer-defined `Swarm` (`strands.multiagent.Swarm`)**: You define the exact agent nodes and entry point; agents hand off autonomously until one finishes without handing off.
- **Developer-defined `Graph` (`strands.multiagent.GraphBuilder`)**: You define nodes, directed edges, and optional `EdgeCondition` predicates for deterministic branching and fan-out/fan-in.
- **Model-defined `make_swarm` / `make_graph` / `make_subagent` (`strands.vended_tools`)**: The model designs the team at runtime, bounded by developer-set axis policies (`Inherit`, `Fixed`, `Choice`, `Open`, `Preset`) and hard safety caps.

## Steps

### Option A: Wrap a developer-defined `Swarm` or `Graph` as a specialist tool

1. Create a module under `src/multi_agent_setup/agents/specialists/` (for example, `research_swarm.py`).
2. Build fresh node `Agent` instances per request using `ctx.model_factory.build(role="specialist", decision_model=ctx.decision_model)` so concurrent requests stay isolated.
3. Construct the `Swarm` or `Graph` with explicit limits:
   ```python
   from strands import Agent, ToolContext, tool
   from strands.multiagent import Swarm

   @tool(name="research_swarm", description="Collaborative research and synthesis team.", context=True)
   async def run_research_swarm(tool_context: ToolContext, task: str) -> str:
       swarm = Swarm(
           [researcher, writer, reviewer],
           entry_point=researcher,
           max_handoffs=8,
           max_iterations=12,
           execution_timeout=180.0,
           node_timeout=60.0,
           repetitive_handoff_detection_window=6,
           repetitive_handoff_min_unique_agents=2,
       )
       result = await swarm.invoke_async(task, invocation_state=tool_context.invocation_state)
       return str(result)
   ```
   For a DAG, use `GraphBuilder().add_node(a, "a")`, `.add_edge("a", "b")`, `.set_entry_point("a")`, `.build()`.
4. Expose it on a specialist's `tools_builder` or register it directly on the orchestrator in `src/multi_agent_setup/agents/orchestrator.py`.

### Option B: Give a specialist a bounded model-defined `make_swarm` / `make_graph` tool

1. Import axis policies from `strands.multiagent` (`Choice`, `Fixed`, `Inherit`, `Open`, `Preset`) and `make_swarm` / `make_graph` from `strands.vended_tools`.
2. Always pin `model=Fixed(...)` (or `Inherit()`), restrict `tools=Fixed([...])` or `Choice([...])`, and set `max_agents`, `max_handoffs`, `max_iterations`, `execution_timeout`, and `node_timeout`:
   ```python
   from strands.multiagent import Fixed, Inherit, Preset
   from strands.vended_tools import make_swarm

   team_tool = make_swarm(
       presets={
           "researcher": Preset(instructions="Gather and verify facts.", description="Research"),
           "writer": Preset(instructions="Produce concise final output.", description="Writing"),
       },
       default_preset="researcher",
       tools=Inherit(),
       model=Inherit(),
       max_agents=4,
       max_handoffs=8,
       max_iterations=12,
       execution_timeout=180.0,
       node_timeout=60.0,
   )
   ```
3. Return `team_tool` from the specialist's `tools_builder` in `src/multi_agent_setup/agents/specialists/`.

## Verify
- Test with deterministic stub models in `tests/` verifying handoff/node caps and request isolation.
- Run `uv run ruff check src tests && uv run mypy src tests && uv run pytest -v`.
