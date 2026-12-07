"""Domain-agnostic retrieval / RAG specialist subagent skeleton."""

from __future__ import annotations

from multi_agent_setup.agents.registry import SubagentSpec
from multi_agent_setup.loop.working_memory import read_working_memory, write_working_memory


def build_retrieval_agent_spec() -> SubagentSpec:
    """Construct the SubagentSpec for knowledge retrieval via Strands MemoryManager."""
    return SubagentSpec(
        name="retrieval_agent",
        description=(
            "Retrieves grounded context from the configured knowledge base or RAG backend "
            "and shares summarized findings via working memory."
        ),
        routing_hint="Questions requiring retrieval from documents, knowledge bases, or RAG.",
        system_prompt=(
            "You are a focused retrieval specialist. Ground answers in the configured "
            "memory/RAG store, read shared working memory for context from peer agents, and "
            "store concise verified findings in shared working memory when useful."
        ),
        tools_builder=lambda _ctx: [read_working_memory, write_working_memory],
        memory_manager_builder=lambda ctx: ctx.knowledge_memory_manager,
    )
