"""Main Orchestrator factory managing per-request isolation and shared stateless resources."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field
from typing import Any

from strands import Agent
from strands.storage import Storage
from strands.types.agent import Limits

from multi_agent_setup.agents.registry import SubagentBuildContext, SubagentRegistry
from multi_agent_setup.agents.specialists import create_default_registry
from multi_agent_setup.config import Settings
from multi_agent_setup.loop.hooks import AgentLoopTracerPlugin, ToolQuotaHook
from multi_agent_setup.loop.middleware import register_loop_middlewares
from multi_agent_setup.loop.working_memory import (
    WORKING_MEMORY_STATE_KEY,
    SharedWorkingMemory,
    TraceEntry,
    read_working_memory,
    write_working_memory,
)
from multi_agent_setup.models.factory import ModelProviderFactory
from multi_agent_setup.persistence.domain_db import DomainRepository
from multi_agent_setup.persistence.factory import (
    create_domain_repository,
    create_session_manager,
    create_storage,
)
from multi_agent_setup.rag.store import ScopedUserMemoryStore, VectorKnowledgeStore
from multi_agent_setup.rag.wiring import build_memory_manager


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

    Stateless / pooled singletons (ModelProviderFactory, Storage, DomainRepository,
    VectorKnowledgeStore, SubagentRegistry) live once per process, while each request builds
    an isolated Strands Agent tree so concurrent users never collide or mutate shared state.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        storage: Storage[Any, Any] | None = None,
        domain_repo: DomainRepository | None = None,
        knowledge_store: VectorKnowledgeStore | None = None,
        registry: SubagentRegistry | None = None,
        model_factory: ModelProviderFactory | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.storage = storage or create_storage(self.settings)
        self.domain_repo = domain_repo or create_domain_repository(self.settings)
        self.knowledge_store = knowledge_store or VectorKnowledgeStore(seed=True)
        self.registry = registry or create_default_registry(
            enabled_names=self.settings.enabled_subagents
        )
        self.model_factory = model_factory or ModelProviderFactory(self.settings)

    def build_orchestrator(
        self,
        *,
        user_id: str,
        session_id: str,
        working_memory: SharedWorkingMemory | None = None,
    ) -> Agent:
        """Assemble a fresh Main Orchestrator Agent + active specialist tools for one request."""
        wm = working_memory or SharedWorkingMemory()
        user_memory_store = ScopedUserMemoryStore(user_id=user_id, storage=self.storage)

        ctx = SubagentBuildContext(
            settings=self.settings,
            model_factory=self.model_factory,
            domain_repo=self.domain_repo,
            knowledge_store=self.knowledge_store,
            user_memory_store=user_memory_store,
            user_id=user_id,
            session_id=session_id,
            working_memory=wm,
        )

        active_specs = self.registry.list_specs()
        specialist_tools = self.registry.build_tools(ctx)
        routing_lines = "\n".join(
            f"- {spec.name}: {spec.routing_hint}" for spec in active_specs
        )
        system_prompt = (
            "You are the Main Orchestrator coordinating specialized subagents.\n"
            "Delegate domain tasks to the appropriate specialist tool(s), combine their outputs "
            "into a clear final answer, or answer simple greetings directly.\n\n"
            f"Available specialists:\n{routing_lines or '(none registered)'}"
        )

        scoped_session_id = f"{user_id}:{session_id}"
        session_manager = create_session_manager(scoped_session_id, self.storage)
        memory_manager = build_memory_manager(
            [user_memory_store],
            enable_search_tool=True,
            enable_injection=True,
            max_entries=self.settings.rag_top_k,
        )
        tracer_plugin = AgentLoopTracerPlugin(
            agent_name="main_orchestrator",
            default_working_memory=wm,
        )

        orchestrator = Agent(
            name="main_orchestrator",
            model=self.model_factory.build(role="orchestrator"),
            system_prompt=system_prompt,
            tools=[*specialist_tools, read_working_memory, write_working_memory],
            storage=self.storage,
            session_manager=session_manager,
            memory_manager=memory_manager,
            plugins=[tracer_plugin],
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
