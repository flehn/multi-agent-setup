"""RAG wiring helpers: Agentic RAG tool, Pre-Model ContextInjector, and Strands MemoryManager."""

from __future__ import annotations

from strands import ToolContext, tool
from strands.injection.types import InjectionContext
from strands.memory import MemoryInjectionConfig, MemoryManager, MemoryStore, MemoryToolConfig
from strands.memory.types import SearchOptions
from strands.vended_plugins.context_injector import ContextInjector

from multi_agent_setup.loop.working_memory import get_or_create_working_memory
from multi_agent_setup.rag.store import VectorKnowledgeStore


def build_rag_search_tool(store: VectorKnowledgeStore, *, top_k: int = 3):
    """Pattern 1 — Agentic RAG: exposes retrieval as an explicit tool inside ExecuteToolStage."""

    @tool(context=True)
    async def search_knowledge_base(tool_context: ToolContext, query: str) -> str:
        """Search the vector knowledge base for architecture, SLA policies, and cloud scaling docs.

        Args:
            query: Natural-language search query describing what knowledge is needed.

        Returns:
            Formatted knowledge snippets with source metadata, or a notice if nothing matched.
        """
        wm = get_or_create_working_memory(tool_context.invocation_state)
        wm.record_trace("knowledge_specialist", "tool", "search_knowledge_base", query=query)

        entries = await store.search(query, options=SearchOptions(max_search_results=top_k))
        if not entries:
            return "No matching knowledge base entries found."
        return "\n".join(f"- {entry.content}" for entry in entries)

    return search_knowledge_base


def build_rag_context_injector(store: VectorKnowledgeStore, *, top_k: int = 3) -> ContextInjector:
    """Pattern 2 — Pre-Model RAG Injection: folds top-k chunks before InvokeModelStage."""

    async def render_rag_context(context: InjectionContext) -> str | None:
        if not context.messages:
            return None

        query = ""
        for msg in reversed(context.messages):
            if msg.get("role") != "user":
                continue
            content = msg.get("content", [])
            if any(isinstance(b, dict) and "toolResult" in b for b in content):
                continue
            parts = [
                b["text"]
                for b in content
                if isinstance(b, dict) and "text" in b
            ]
            candidate = "\n".join(parts).strip()
            if candidate:
                query = candidate
                break

        if not query:
            return None

        entries = await store.search(query, options=SearchOptions(max_search_results=top_k))
        if not entries:
            return None

        lines = "\n".join(f"- {entry.content}" for entry in entries)
        return f"<knowledge_context>\n{lines}\n</knowledge_context>"

    return ContextInjector(
        render_rag_context,
        name="mas:rag-context-injector",
        trigger="everyTurn",
    )


def build_memory_manager(
    stores: list[MemoryStore],
    *,
    enable_search_tool: bool = True,
    enable_injection: bool = True,
    max_entries: int = 3,
) -> MemoryManager:
    """Wire Strands' built-in MemoryManager around one or more MemoryStore backends."""
    search_cfg: MemoryToolConfig | bool = (
        MemoryToolConfig(
            name="search_memory",
            description="Search persistent cross-session user memory and long-term knowledge.",
        )
        if enable_search_tool
        else False
    )
    injection_cfg: MemoryInjectionConfig | bool = (
        MemoryInjectionConfig(max_entries=max_entries) if enable_injection else False
    )
    return MemoryManager(
        stores=stores,
        search_tool_config=search_cfg,
        add_tool_config=False,
        injection=injection_cfg,
    )
