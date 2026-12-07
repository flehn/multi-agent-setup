"""Tests for SubagentRegistry add/remove, SharedWorkingMemory handoff, and direct delegation."""

from __future__ import annotations

from typing import Any

from strands import tool
from strands.types.content import Messages
from strands.types.tools import ToolSpec
from tests.conftest import StubModelFactory, latest_turn_prompt_and_results

from multi_agent_setup.agents.orchestrator import AgentSystemFactory
from multi_agent_setup.agents.registry import SubagentRegistry, SubagentSpec
from multi_agent_setup.config import Settings


async def test_default_agents_and_dynamic_registration() -> None:
    def orch_responder(messages: Messages, specs: list[ToolSpec], _sys: str) -> dict[str, Any]:
        prompt, results = latest_turn_prompt_and_results(messages)
        names = {s["name"] for s in specs}
        if "custom_reviewer" in names and "custom_reviewer" not in results:
            return {"tool_calls": [{"name": "custom_reviewer", "input": {"query": prompt}}]}
        return {"text": results.get("custom_reviewer", ["direct"])[0]}

    def spec_responder(messages: Messages, specs: list[ToolSpec], _sys: str) -> dict[str, Any]:
        prompt, results = latest_turn_prompt_and_results(messages)
        names = {s["name"] for s in specs}
        if "echo_tool" in names and "echo_tool" not in results:
            return {"tool_calls": [{"name": "echo_tool", "input": {"text": prompt}}]}
        return {"text": f"reviewed:{results.get('echo_tool', [''])[0]}"}

    settings = Settings(model_provider="bedrock", storage_backend="memory")
    factory = AgentSystemFactory(
        settings,
        model_factory=StubModelFactory(
            settings,
            orchestrator_responder=orch_responder,
            specialist_responder=spec_responder,
        ),
    )

    assert [s.name for s in factory.registry.list_specs()] == ["retrieval_agent", "task_agent"]

    @tool
    def echo_tool(text: str) -> str:
        """Echo input text."""
        return text.upper()

    factory.registry.register(
        SubagentSpec(
            name="custom_reviewer",
            description="Reviews input using echo_tool.",
            routing_hint="Review workflows.",
            system_prompt="You are custom_reviewer.",
            tools_builder=lambda _ctx: [echo_tool],
        )
    )

    orch = factory.build_orchestrator(user_id="u-reg", session_id="s-1")
    assert "custom_reviewer" in orch.tool_names
    assert "custom_reviewer" in (orch.system_prompt or "")

    out = await factory.invoke("hello", user_id="u-reg", session_id="s-1")
    assert out.answer == "reviewed:HELLO"

    assert factory.registry.unregister("custom_reviewer") is True
    assert factory.registry.unregister("custom_reviewer") is False
    orch_fresh = factory.build_orchestrator(user_id="u-reg", session_id="s-2")
    assert "custom_reviewer" not in orch_fresh.tool_names
    assert "custom_reviewer" not in (orch_fresh.system_prompt or "")


async def test_shared_working_memory_across_specialists() -> None:
    def orch_responder(messages: Messages, _specs: list[ToolSpec], _sys: str) -> dict[str, Any]:
        prompt, results = latest_turn_prompt_and_results(messages)
        if "task_agent" not in results:
            return {"tool_calls": [{"name": "task_agent", "input": {"query": prompt}}]}
        if "retrieval_agent" not in results:
            return {"tool_calls": [{"name": "retrieval_agent", "input": {"query": prompt}}]}
        return {"text": f"{results['task_agent'][0]} | {results['retrieval_agent'][0]}"}

    def spec_responder(messages: Messages, specs: list[ToolSpec], sys: str) -> dict[str, Any]:
        _, results = latest_turn_prompt_and_results(messages)
        if "task-execution" in sys:
            if "write_working_memory" not in results:
                return {
                    "tool_calls": [
                        {
                            "name": "write_working_memory",
                            "input": {
                                "key": "artifact",
                                "value": "payload-42",
                                "author": "task_agent",
                            },
                        }
                    ]
                }
            return {"text": "wrote-artifact"}
        if "read_working_memory" not in results:
            return {"tool_calls": [{"name": "read_working_memory", "input": {"key": "artifact"}}]}
        return {"text": f"saw:{results['read_working_memory'][0]}"}

    settings = Settings(model_provider="bedrock", storage_backend="memory")
    factory = AgentSystemFactory(
        settings,
        model_factory=StubModelFactory(
            settings,
            orchestrator_responder=orch_responder,
            specialist_responder=spec_responder,
        ),
    )

    out = await factory.invoke("run handoff", user_id="u-wm", session_id="s-wm")
    assert out.working_memory["artifact"]["value"] == "payload-42"
    assert out.working_memory["artifact"]["author"] == "task_agent"
    assert "payload-42" in out.answer


async def test_direct_delegation_mode() -> None:
    def orch_responder(messages: Messages, _specs: list[ToolSpec], _sys: str) -> dict[str, Any]:
        prompt, _ = latest_turn_prompt_and_results(messages)
        return {"tool_calls": [{"name": "delegate_agent", "input": {"input": prompt}}]}

    def spec_responder(messages: Messages, _specs: list[ToolSpec], _sys: str) -> dict[str, Any]:
        prompt, _ = latest_turn_prompt_and_results(messages)
        return {"text": f"raw-specialist:{prompt}"}

    registry = SubagentRegistry()
    registry.register(
        SubagentSpec(
            name="delegate_agent",
            description="Passes response straight back to caller.",
            routing_hint="Direct passthrough.",
            system_prompt="You are delegate_agent.",
            tools_builder=lambda _ctx: [],
            delegate=True,
        )
    )

    settings = Settings(model_provider="bedrock", storage_backend="memory")
    factory = AgentSystemFactory(
        settings,
        registry=registry,
        model_factory=StubModelFactory(
            settings,
            orchestrator_responder=orch_responder,
            specialist_responder=spec_responder,
        ),
    )

    out = await factory.invoke("passthrough", user_id="u-del", session_id="s-del")
    assert out.stop_reason == "end_turn"
    assert out.answer == "raw-specialist:passthrough"
