"""Main Orchestrator factory managing per-request isolation and shared stateless resources."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field
from typing import Any

from strands import Agent
from strands.decisions import DecisionModel
from strands.plugins import Plugin
from strands.storage import Storage
from strands.tools.mcp import MCPClient
from strands.types.agent import Limits

from multi_agent_setup.agents.registry import SubagentBuildContext, SubagentRegistry
from multi_agent_setup.agents.specialists import create_default_registry
from multi_agent_setup.config import Settings
from multi_agent_setup.decisions.factory import (
    create_decision_loop_plugin,
    create_decision_model,
)
from multi_agent_setup.loop.hooks import AgentLoopTracerPlugin, ToolQuotaHook
from multi_agent_setup.loop.middleware import register_loop_middlewares
from multi_agent_setup.loop.working_memory import (
    WORKING_MEMORY_STATE_KEY,
    SharedWorkingMemory,
    TraceEntry,
    read_working_memory,
    write_working_memory,
)
from multi_agent_setup.memory.factory import (
    create_knowledge_memory_manager,
    create_user_memory_manager,
)
from multi_agent_setup.models.factory import ModelProviderFactory
from multi_agent_setup.storage.factory import create_session_manager, create_storage
from multi_agent_setup.tools.mcp import create_http_mcp_client


@dataclass(slots=True)
class InvocationOutput:
    """Structured output returned from a multi-agent invocation."""

    answer: str
    stop_reason: str
    session_id: str
    user_id: str
    working_memory: dict[str, Any] = field(default_factory=dict)
    loop_trace: list[TraceEntry] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


class AgentSystemFactory:
    """Thread-safe, request-scoped orchestrator factory designed for high concurrency.

    Stateless / pooled singletons (ModelProviderFactory, DecisionModel, Storage, MCPClients,
    SubagentRegistry) live once per process, while each request constructs an isolated Strands
    Agent tree so concurrent users never collide or mutate shared state.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        storage: Storage[Any, Any] | None = None,
        registry: SubagentRegistry | None = None,
        model_factory: ModelProviderFactory | None = None,
        decision_model: DecisionModel | None = None,
        mcp_clients: list[MCPClient] | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.storage = storage or create_storage(self.settings)
        self.registry = registry or create_default_registry(
            enabled_names=self.settings.enabled_subagents
        )
        self.model_factory = model_factory or ModelProviderFactory(self.settings)
        self.decision_model: DecisionModel | None = (
            decision_model
            if decision_model is not None
            else create_decision_model(self.settings, self.model_factory)
        )
        self.mcp_clients = (
            mcp_clients
            if mcp_clients is not None
            else [create_http_mcp_client(url) for url in self.settings.mcp_server_urls]
        )

    def build_orchestrator(
        self,
        *,
        user_id: str,
        session_id: str,
        working_memory: SharedWorkingMemory | None = None,
    ) -> Agent:
        """Assemble a fresh Main Orchestrator Agent + active specialist tools for one request."""
        wm = working_memory or SharedWorkingMemory()
        knowledge_memory_manager = create_knowledge_memory_manager(self.settings, self.storage)
        user_memory_manager = create_user_memory_manager(self.settings, self.storage, user_id)

        ctx = SubagentBuildContext(
            settings=self.settings,
            model_factory=self.model_factory,
            storage=self.storage,
            knowledge_memory_manager=knowledge_memory_manager,
            mcp_clients=list(self.mcp_clients),
            user_id=user_id,
            session_id=session_id,
            working_memory=wm,
            decision_model=self.decision_model,
        )

        active_specs = self.registry.list_specs()
        specialist_tools = self.registry.build_tools(ctx)
        routing_lines = "\n".join(
            f"- {spec.name}: {spec.routing_hint}" for spec in active_specs
        )
        system_prompt = (
            "You are the Main Orchestrator coordinating specialized subagents.\n"
            "Delegate tasks to the appropriate specialist tool(s), synthesize their results "
            "into a clear response, or answer simple requests directly.\n\n"
            f"Available specialists:\n{routing_lines or '(none registered)'}"
        )

        scoped_session_id = f"{user_id}:{session_id}"
        session_manager = create_session_manager(scoped_session_id, self.storage)
        plugins: list[Plugin] = [
            AgentLoopTracerPlugin(
                agent_name="main_orchestrator",
                default_working_memory=wm,
            )
        ]
        decision_plugin = create_decision_loop_plugin(
            self.settings,
            self.decision_model,
            agent_name="main_orchestrator",
            working_memory=wm,
        )
        if decision_plugin is not None:
            plugins.append(decision_plugin)

        orchestrator = Agent(
            name="main_orchestrator",
            model=self.model_factory.build(
                role="orchestrator",
                decision_model=self.decision_model,
            ),
            system_prompt=system_prompt,
            tools=[*specialist_tools, read_working_memory, write_working_memory],
            storage=self.storage,
            session_manager=session_manager,
            memory_manager=user_memory_manager,
            plugins=plugins,
            hooks=[
                ToolQuotaHook(
                    agent_name="main_orchestrator",
                    max_tool_calls=self.settings.max_tool_calls_per_invocation,
                )
            ],
            callback_handler=None,
        )
        register_loop_middlewares(
            orchestrator,
            agent_name="main_orchestrator",
            working_memory=wm,
        )
        return orchestrator

    async def invoke(
        self,
        prompt: str,
        *,
        user_id: str,
        session_id: str,
        request_id: str | None = None,
        cancel_signal: threading.Event | None = None,
        max_turns: int | None = None,
        max_total_tokens: int | None = None,
    ) -> InvocationOutput:
        """Execute one isolated multi-agent invocation with limits, cancellation, and tracing."""
        wm = SharedWorkingMemory()
        signal = cancel_signal or threading.Event()
        orchestrator = self.build_orchestrator(
            user_id=user_id,
            session_id=session_id,
            working_memory=wm,
        )

        invocation_state: dict[str, Any] = {
            WORKING_MEMORY_STATE_KEY: wm,
            "user_id": user_id,
            "session_id": session_id,
            "request_id": request_id or "req-local",
        }
        limits: Limits = {
            "turns": max_turns or self.settings.orchestrator_max_turns,
            "total_tokens": max_total_tokens or self.settings.max_total_tokens,
        }

        coro = orchestrator.invoke_async(
            prompt,
            invocation_state=invocation_state,
            idempotency_token=request_id,
            cancel_signal=signal,
            limits=limits,
        )
        try:
            result = await asyncio.wait_for(
                coro,
                timeout=self.settings.request_timeout_seconds,
            )
        except TimeoutError:
            signal.set()
            raise

        metrics_summary: dict[str, Any] = {}
        if getattr(result, "metrics", None) is not None and hasattr(result.metrics, "get_summary"):
            metrics_summary = result.metrics.get_summary()

        return InvocationOutput(
            answer=str(result).strip(),
            stop_reason=str(result.stop_reason),
            session_id=session_id,
            user_id=user_id,
            working_memory=wm.snapshot(),
            loop_trace=wm.get_trace(),
            metrics=metrics_summary,
        )
