"""Knowledge & RAG specialist subagent definition."""

from __future__ import annotations

from typing import Any

from strands.plugins import Plugin

from multi_agent_setup.agents.registry import SubagentBuildContext, SubagentSpec
from multi_agent_setup.loop.working_memory import read_working_memory, write_working_memory
from multi_agent_setup.mcp_integration.strands_mcp import create_strands_docs_mcp_client
from multi_agent_setup.rag.wiring import build_rag_context_injector, build_rag_search_tool


def _build_knowledge_tools(ctx: SubagentBuildContext) -> list[Any]:
    tools: list[Any] = [read_working_memory, write_working_memory]
    if ctx.settings.rag_mode in ("tool", "hybrid"):
        tools.append(
            build_rag_search_tool(ctx.knowledge_store, top_k=ctx.settings.rag_top_k)
        )
    if ctx.settings.enable_strands_mcp_tool:
        tools.append(create_strands_docs_mcp_client())
    return tools


def _build_knowledge_plugins(ctx: SubagentBuildContext) -> list[Plugin]:
    if ctx.settings.rag_mode in ("inject", "hybrid"):
        return [build_rag_context_injector(ctx.knowledge_store, top_k=ctx.settings.rag_top_k)]
    return []


def build_knowledge_specialist_spec() -> SubagentSpec:
    """Construct the declarative SubagentSpec for the Knowledge & RAG specialist."""
    return SubagentSpec(
        name="knowledge_specialist",
        description=(
            "Answers questions about SLA policies, multi-agent architecture, Strands hooks and "
            "middleware, RAG patterns, and AWS Bedrock / GCP Vertex AI deployment rules."
        ),
        routing_hint=(
            "Architecture, SLA policies, cloud deployment guidelines (AWS/GCP), Strands SDK, "
            "or documentation lookups."
        ),
        system_prompt=(
            "You are knowledge_specialist, a focused RAG and architecture expert.\n"
            "Retrieve relevant guidance from the knowledge base or injected <knowledge_context>, "
            "consult SharedWorkingMemory when operational context is present, cite sources "
            "clearly, and write concise guidance to SharedWorkingMemory for synthesis."
        ),
        tools_builder=_build_knowledge_tools,
        plugins_builder=_build_knowledge_plugins,
    )
