"""Tests verifying exact Strands Agent Loop lifecycle ordering, limits, quotas, and cancellation."""

from __future__ import annotations

import threading
from pathlib import Path

from multi_agent_setup.agents.orchestrator import AgentSystemFactory
from multi_agent_setup.config import Settings


def _make_settings(tmp_path: Path, **overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "model_provider": "scripted",
        "storage_backend": "sqlite",
        "storage_path": str(tmp_path / "storage.db"),
        "domain_db_path": str(tmp_path / "domain.db"),
        "rag_mode": "hybrid",
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


async def test_agent_loop_hooks_and_middleware_ordering(tmp_path: Path) -> None:
    factory = AgentSystemFactory(_make_settings(tmp_path))
    output = await factory.invoke(
        "Check tenant acme-prod metrics and our enterprise SLA policy.",
        user_id="user-loop",
        session_id="sess-loop",
        request_id="req-loop-1",
    )

    assert output.stop_reason == "end_turn"
    trace = output.loop_trace
    assert len(trace) > 10

    main_events = [e.event_name for e in trace if e.agent_name == "main_orchestrator"]
    assert main_events[0] == "BeforeInvocationEvent"
    assert main_events[-1] == "AfterInvocationEvent"

    # Confirm exact Hook <-> Middleware interleaving in the outer orchestrator loop
    expected_subsequence = [
        "BeforeInvocationEvent",
        "MessageAddedEvent",
        "BeforeModelCallEvent",
        "InvokeModelStage.Input",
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
        if ev == expected_subsequence[pos]:
            pos += 1
            if pos == len(expected_subsequence):
                break
    assert pos == len(expected_subsequence), f"Missing lifecycle sequence in: {main_events}"

    # Verify nested subagent hooks and middlewares also fired inside the same trace
    agents_seen = {e.agent_name for e in trace}
    assert {"main_orchestrator", "operations_specialist", "knowledge_specialist"} <= agents_seen


async def test_turn_limits_and_tool_quota_hook(tmp_path: Path) -> None:
    # 1. Verify orchestrator turn limit stops a forced tool loop gracefully
    factory = AgentSystemFactory(
        _make_settings(tmp_path, orchestrator_max_turns=2, max_tool_calls_per_invocation=10)
    )
    out_turns = await factory.invoke(
        "[FORCE_TOOL_LOOP] repeat forever",
        user_id="user-limit",
        session_id="sess-limit-1",
    )
    assert out_turns.stop_reason == "limit_turns"

    # 2. Verify ToolQuotaHook cancels excessive tool calls beyond budget
    quota_factory = AgentSystemFactory(
        _make_settings(tmp_path, orchestrator_max_turns=5, max_tool_calls_per_invocation=1)
    )
    out_quota = await quota_factory.invoke(
        "[FORCE_TOOL_LOOP] hit quota",
        user_id="user-quota",
        session_id="sess-quota-1",
    )
    tool_results = [
        e for e in out_quota.loop_trace
        if e.agent_name == "main_orchestrator" and e.event_name == "AfterToolCallEvent"
    ]
    assert len(tool_results) >= 2
    statuses = [e.details.get("status") for e in tool_results]
    assert "error" in statuses


async def test_cooperative_cancel_signal(tmp_path: Path) -> None:
    factory = AgentSystemFactory(_make_settings(tmp_path, scripted_latency_ms=25.0))
    cancel_event = threading.Event()
    cancel_event.set()

    out = await factory.invoke(
        "Check tenant acme-prod metrics and SLA policy.",
        user_id="user-cancel",
        session_id="sess-cancel",
        cancel_signal=cancel_event,
    )
    assert out.stop_reason == "cancelled"
