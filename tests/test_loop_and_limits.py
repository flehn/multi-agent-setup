"""Tests for Agent Loop lifecycle hooks, non-mutating middleware, limits, and cancellation."""

from __future__ import annotations

import threading
from typing import Any

from strands.types.content import Messages
from strands.types.tools import ToolSpec
from tests.conftest import StubModelFactory, latest_turn_prompt_and_results

from multi_agent_setup.agents.orchestrator import AgentSystemFactory
from multi_agent_setup.config import Settings


async def test_loop_hooks_and_non_mutating_middleware() -> None:
    def orch_responder(messages: Messages, specs: list[ToolSpec], _sys: str) -> dict[str, Any]:
        prompt, results = latest_turn_prompt_and_results(messages)
        if "task_agent" not in results:
            return {"tool_calls": [{"name": "task_agent", "input": {"query": prompt}}]}
        return {"text": f"done:{results['task_agent'][0]}"}

    def spec_responder(messages: Messages, _specs: list[ToolSpec], _sys: str) -> dict[str, Any]:
        prompt, results = latest_turn_prompt_and_results(messages)
        if "write_working_memory" not in results:
            return {
                "tool_calls": [
                    {
                        "name": "write_working_memory",
                        "input": {"key": "step", "value": prompt, "author": "task_agent"},
                    }
                ]
            }
        return {"text": "task-complete"}

    settings = Settings(model_provider="bedrock", storage_backend="memory")
    factory = AgentSystemFactory(
        settings,
        model_factory=StubModelFactory(
            settings,
            orchestrator_responder=orch_responder,
            specialist_responder=spec_responder,
        ),
    )

    out = await factory.invoke(
        "execute-work",
        user_id="u-1",
        session_id="s-1",
        request_id="req-cache-check",
    )

    assert out.stop_reason == "end_turn"
    assert out.answer == "done:task-complete"
    assert out.working_memory["step"]["value"] == "execute-work"

    main_events = [e.event_name for e in out.loop_trace if e.agent_name == "main_orchestrator"]
    expected = [
        "BeforeInvocationEvent",
        "MessageAddedEvent",
        "BeforeModelCallEvent",
        "InvokeModelStage.Start",
        "InvokeModelStage.End",
        "AfterModelCallEvent",
        "BeforeToolsEvent",
        "BeforeToolCallEvent",
        "ExecuteToolStage.Start",
        "ExecuteToolStage.End",
        "AfterToolCallEvent",
        "AfterToolsEvent",
        "AfterInvocationEvent",
    ]
    pos = 0
    for ev in main_events:
        if ev == expected[pos]:
            pos += 1
            if pos == len(expected):
                break
    assert pos == len(expected), f"Missing sequence in {main_events}"
    assert "task_agent" in {e.agent_name for e in out.loop_trace}

    # Confirm middleware does not inject per-request IDs into system_prompt (prompt cache friendly)
    orch = factory.build_orchestrator(user_id="u-1", session_id="s-1")
    assert "req-cache-check" not in (orch.system_prompt or "")


async def test_turn_limits_and_tool_quota() -> None:
    def infinite_tool(messages: Messages, _specs: list[ToolSpec], _sys: str) -> dict[str, Any]:
        return {"tool_calls": [{"name": "read_working_memory", "input": {}}]}

    settings = Settings(
        model_provider="bedrock",
        storage_backend="memory",
        orchestrator_max_turns=2,
        max_tool_calls_per_invocation=10,
    )
    factory_turns = AgentSystemFactory(
        settings,
        model_factory=StubModelFactory(settings, orchestrator_responder=infinite_tool),
    )
    out_turns = await factory_turns.invoke("loop", user_id="u-1", session_id="s-2")
    assert out_turns.stop_reason == "limit_turns"

    quota_settings = Settings(
        model_provider="bedrock",
        storage_backend="memory",
        orchestrator_max_turns=4,
        max_tool_calls_per_invocation=1,
    )
    factory_quota = AgentSystemFactory(
        quota_settings,
        model_factory=StubModelFactory(quota_settings, orchestrator_responder=infinite_tool),
    )
    out_quota = await factory_quota.invoke("loop", user_id="u-1", session_id="s-3")
    tool_statuses = [
        e.details.get("status")
        for e in out_quota.loop_trace
        if e.agent_name == "main_orchestrator" and e.event_name == "AfterToolCallEvent"
    ]
    assert "error" in tool_statuses


async def test_cooperative_cancel_signal() -> None:
    settings = Settings(model_provider="bedrock", storage_backend="memory")
    factory = AgentSystemFactory(
        settings,
        model_factory=StubModelFactory(settings, latency_ms=20.0),
    )
    cancel_signal = threading.Event()
    cancel_signal.set()

    out = await factory.invoke(
        "cancel me",
        user_id="u-1",
        session_id="s-4",
        cancel_signal=cancel_signal,
    )
    assert out.stop_reason == "cancelled"
