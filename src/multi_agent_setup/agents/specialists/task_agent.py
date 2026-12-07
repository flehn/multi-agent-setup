"""Domain-agnostic execution / tool-use specialist subagent skeleton."""

from __future__ import annotations

from multi_agent_setup.agents.registry import SubagentSpec
from multi_agent_setup.loop.working_memory import read_working_memory, write_working_memory


def build_task_agent_spec() -> SubagentSpec:
    """Construct the SubagentSpec for executing domain tools and external MCP capabilities.

    Extend ``tools_builder`` with your domain ``@tool`` functions or database clients.
    """
    return SubagentSpec(
        name="task_agent",
        description=(
            "Executes structured domain actions, external APIs, and configured MCP server tools, "
            "persisting intermediate artifacts to shared working memory."
        ),
        routing_hint="Action execution, structured lookups, and external MCP tool workflows.",
        system_prompt=(
            "You are a focused task-execution specialist. Use your available tools and MCP "
            "integrations accurately, and write structured outputs to shared working memory "
            "when peer agents or the orchestrator need them."
        ),
        tools_builder=lambda ctx: [
            read_working_memory,
            write_working_memory,
            *ctx.mcp_clients,
        ],
    )
