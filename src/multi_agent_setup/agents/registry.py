"""Extensible SubagentSpec and SubagentRegistry for adding/removing specialists cleanly."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from strands import Agent, ToolContext, tool
from strands.decisions import DecisionModel
from strands.memory import MemoryManager
from strands.plugins import Plugin
from strands.storage import Storage
from strands.tools.mcp import MCPClient
from strands.types.agent import Limits
from strands.types.tools import AgentTool

from multi_agent_setup.config import Settings
from multi_agent_setup.decisions.factory import create_decision_loop_plugin
from multi_agent_setup.loop.hooks import AgentLoopTracerPlugin, ToolQuotaHook
from multi_agent_setup.loop.middleware import register_loop_middlewares
from multi_agent_setup.loop.working_memory import SharedWorkingMemory
from multi_agent_setup.models.factory import ModelProviderFactory


@dataclass(slots=True)
class SubagentBuildContext:
    """Shared infrastructure and per-request context passed to specialist builders."""

    settings: Settings
    model_factory: ModelProviderFactory
    storage: Storage[Any, Any]
    knowledge_memory_manager: MemoryManager | None
    mcp_clients: list[MCPClient]
    user_id: str
    session_id: str
    working_memory: SharedWorkingMemory
    decision_model: DecisionModel | None = None


@dataclass(slots=True)
class SubagentSpec:
    """Declarative specification for registering a specialist subagent."""

    name: str
    description: str
    routing_hint: str
    system_prompt: str
    tools_builder: Callable[[SubagentBuildContext], list[Any]]
    plugins_builder: Callable[[SubagentBuildContext], list[Plugin]] | None = None
    memory_manager_builder: Callable[[SubagentBuildContext], MemoryManager | None] | None = None
    max_turns: int | None = None
    max_total_tokens: int | None = None
    delegate: bool = False
    preserve_context: bool = False
    enable_before_model_decision: bool | None = None
    enable_after_tools_decision: bool | None = None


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
        use_before_decision = (
            spec.enable_before_model_decision
            if spec.enable_before_model_decision is not None
            else (
                ctx.settings.apply_decisions_to_subagents
                and ctx.settings.enable_before_model_decision
            )
        )
        use_after_decision = (
            spec.enable_after_tools_decision
            if spec.enable_after_tools_decision is not None
            else (
                ctx.settings.apply_decisions_to_subagents
                and ctx.settings.enable_after_tools_decision
            )
        )
        decision_plugin = create_decision_loop_plugin(
            ctx.settings,
            ctx.decision_model,
            agent_name=spec.name,
            working_memory=ctx.working_memory,
            enable_before_model=use_before_decision,
            enable_after_tools=use_after_decision,
        )
        if decision_plugin is not None:
            plugins.append(decision_plugin)
        if spec.plugins_builder is not None:
            plugins.extend(spec.plugins_builder(ctx))

        memory_manager = (
            spec.memory_manager_builder(ctx) if spec.memory_manager_builder is not None else None
        )

        subagent = Agent(
            name=spec.name,
            description=spec.description,
            model=ctx.model_factory.build(
                role="specialist",
                decision_model=ctx.decision_model,
            ),
            system_prompt=spec.system_prompt,
            tools=spec.tools_builder(ctx),
            memory_manager=memory_manager,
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
