"""Agent loop customization: hooks, middleware, and shared in-session working memory."""

from multi_agent_setup.loop.hooks import AgentLoopTracerPlugin, ToolQuotaHook
from multi_agent_setup.loop.middleware import register_loop_middlewares
from multi_agent_setup.loop.working_memory import (
    SharedWorkingMemory,
    TraceEntry,
    get_or_create_working_memory,
    read_working_memory,
    write_working_memory,
)

__all__ = [
    "AgentLoopTracerPlugin",
    "SharedWorkingMemory",
    "ToolQuotaHook",
    "TraceEntry",
    "get_or_create_working_memory",
    "read_working_memory",
    "register_loop_middlewares",
    "write_working_memory",
]
