"""Extensible SubagentSpec and SubagentRegistry for zero-touch specialist registration."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from strands import Agent, ToolContext, tool
from strands.plugins import Plugin
from strands.types.agent import Limits
from strands.types.tools import AgentTool

from multi_agent_setup.config import Settings
from multi_agent_setup.loop.hooks import AgentLoopTracerPlugin, ToolQuotaHook
from multi_agent_setup.loop.middleware import register_loop_middlewares
from multi_agent_setup.loop.working_memory import SharedWorkingMemory
from multi_agent_setup.models.factory import ModelProviderFactory
from multi_agent_setup.persistence.domain_db import DomainRepository
from multi_agent_setup.rag.store import ScopedUserMemoryStore, VectorKnowledgeStore


@dataclass(slots=True)
class SubagentBuildContext:
    """Shared dependencies and per-request context passed to specialist builders."""

    settings: Settings
    model_factory: ModelProviderFactory
    domain_repo: DomainRepository
    knowledge_store: VectorKnowledgeStore
    user_memory_store: ScopedUserMemoryStore
    user_id: str
    session_id: str
    working_memory: SharedWorkingMemory


@dataclass(slots=True)
class SubagentSpec:
    """Declarative specification for registering a specialist subagent."""

    name: str
    description: str
    routing_hint: str
    system_prompt: str
    tools_builder: Callable[[SubagentBuildContext], list[Any]]
    plugins_builder: Callable[[SubagentBuildContext], list[Plugin]] | None = None
    max_turns: int | None = None
    max_total_tokens: int | None = None
    delegate: bool = False
    preserve_context: bool = False


class SubagentRegistry:
    """Thread-safe registry enabling runtime addition/removal of subagents."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._specs: dict[str, SubagentSpec] = {}

    def register(self, spec: SubagentSpec, *, overwrite: bool = True) -> None:
        """Register a specialist subagent specification."""
        with self._lock:
            if not overwrite and spec.name in self._specs:
                raise ValueError(f"Subagent '{spec.name}' is already registered.")
            self._specs[spec.name] = spec

    def unregister(self, name: str) -> bool:
        """Remove a specialist subagent by name. Returns True if it existed."""
        with self._lock:
            return self._specs.pop(name, None) is not None

    def get(self, name: str) -> SubagentSpec | None:
        """Retrieve a SubagentSpec by name."""
        with self._lock:
            return self._specs.get(name)

    def list_specs(self, enabled_names: Sequence[str] | None = None) -> list[SubagentSpec]:
        """Return registered specs, optionally filtered to enabled_names."""
        with self._lock:
            if enabled_names is None:
                return list(self._specs.values())
            enabled_set = set(enabled_names)
            return [spec for name, spec in self._specs.items() if name in enabled_set]

    def build_tools(
        self,
        ctx: SubagentBuildContext,
        enabled_names: Sequence[str] | None = None,
    ) -> list[AgentTool]:
        """Instantiate Strands AgentTools for all active specialists for this request."""
        specs = self.list_specs(enabled_names=enabled_names)
        return [self._build_single_tool(spec, ctx) for spec in specs]

    def _build_single_tool(self, spec: SubagentSpec, ctx: SubagentBuildContext) -> AgentTool:
        plugins: list[Plugin] = [
            AgentLoopTracerPlugin(agent_name=spec.name, default_working_memory=ctx.working_memory)
        ]
        if spec.plugins_builder is not None:
            plugins.extend(spec.plugins_builder(ctx))

        subagent = Agent(
            name=spec.name,
            description=spec.description,
            model=ctx.model_factory.build(role="specialist"),
            system_prompt=spec.system_prompt,
            tools=spec.tools_builder(ctx),
            plugins=plugins,
            hooks=[
                ToolQuotaHook(
                    agent_name=spec.name,
                    max_tool_calls=ctx.settings.max_tool_calls_per_invocation,
                )
            ],
            callback_handler=None,
        )
        register_loop_middlewares(subagent, agent_name=spec.name, working_memory=ctx.working_memory)

        if spec.delegate:
            return subagent.as_tool(
                name=spec.name,
                description=spec.description,
                preserve_context=spec.preserve_context,
                delegate=True,
            )

        max_turns = spec.max_turns or ctx.settings.subagent_max_turns
        max_tokens = spec.max_total_tokens or ctx.settings.max_total_tokens
        subagent_limits: Limits = {
            "turns": max_turns,
            "total_tokens": max_tokens,
        }

        @tool(name=spec.name, description=spec.description, context=True)
        async def invoke_specialist(tool_context: ToolContext, query: str) -> str:
            """Delegate a focused task to the specialized subagent.

            Args:
                query: Clear task description and relevant context for the specialist.

            Returns:
                The specialist's final response text.
            """
            result = await subagent.invoke_async(
                query,
                invocation_state=tool_context.invocation_state,
                cancel_signal=tool_context.cancel_signal,
                limits=subagent_limits,
            )
            return str(result).strip()

        return invoke_specialist
