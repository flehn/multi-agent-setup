"""Strands Middleware registration for InvokeModelStage and ExecuteToolStage."""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator, Callable

from strands import Agent
from strands.middleware import ExecuteToolStage, InvokeModelStage
from strands.middleware.stages import ExecuteToolContext, InvokeModelContext
from strands.types._events import TypedEvent

from multi_agent_setup.loop.working_memory import (
    SharedWorkingMemory,
    get_or_create_working_memory,
)


def register_loop_middlewares(
    agent: Agent,
    agent_name: str,
    working_memory: SharedWorkingMemory | None = None,
) -> None:
    """Attach InvokeModelStage.Input and ExecuteToolStage Wrap middleware to an agent.

    Middleware sits inside hooks in Strands' execution stack:
      BeforeModelCallEvent -> InvokeModelStage (Input -> Wrap -> Model) -> AfterModelCallEvent
      BeforeToolCallEvent  -> ExecuteToolStage (Input -> Wrap -> Tool)  -> AfterToolCallEvent
    """

    def enrich_model_context(context: InvokeModelContext) -> InvokeModelContext:
        wm = working_memory or get_or_create_working_memory(context.invocation_state)
        wm.record_trace(
            agent_name,
            "middleware",
            "InvokeModelStage.Input",
            message_count=len(context.messages),
            tool_count=len(context.tool_specs),
        )

        request_id = (context.invocation_state or {}).get("request_id")
        user_id = (context.invocation_state or {}).get("user_id")
        if not request_id and not user_id:
            return context

        # Treat InvokeModelContext as immutable: create a copy via .replace()
        # so agent.system_prompt itself is never mutated across turns.
        base_prompt = context.system_prompt or ""
        marker = "[invocation_context]"
        if marker in base_prompt:
            return context

        meta_suffix = (
            f"\n\n{marker}\n"
            f"user_id={user_id or 'anonymous'} request_id={request_id or 'none'}"
        )
        return context.replace(system_prompt=f"{base_prompt}{meta_suffix}".strip())

    async def measure_tool_execution(
        context: ExecuteToolContext,
        next_fn: Callable[[ExecuteToolContext], AsyncGenerator[TypedEvent, None]],
    ) -> AsyncGenerator[TypedEvent, None]:
        wm = working_memory or get_or_create_working_memory(context.invocation_state)
        tool_name = context.tool_use.get("name", "unknown")
        wm.record_trace(
            agent_name,
            "middleware",
            "ExecuteToolStage.Start",
            tool_name=tool_name,
        )
        started = time.perf_counter()
        try:
            async for event in next_fn(context):
                yield event
        finally:
            duration_ms = (time.perf_counter() - started) * 1000.0
            wm.record_trace(
                agent_name,
                "middleware",
                "ExecuteToolStage.End",
                tool_name=tool_name,
                duration_ms=round(duration_ms, 3),
            )

    agent.add_middleware(InvokeModelStage.Input, enrich_model_context)
    agent.add_middleware(ExecuteToolStage, measure_tool_execution)
