"""FastAPI concurrency and per-request session isolation tests."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from strands.types.content import Messages
from strands.types.tools import ToolSpec
from tests.conftest import StubModelFactory, latest_turn_prompt_and_results

from multi_agent_setup.agents.orchestrator import AgentSystemFactory
from multi_agent_setup.api.app import create_app
from multi_agent_setup.config import Settings


async def test_api_high_concurrency_and_session_isolation() -> None:
    def orch_responder(messages: Messages, _specs: list[ToolSpec], _sys: str) -> dict[str, Any]:
        prompt, results = latest_turn_prompt_and_results(messages)
        if "task_agent" not in results:
            return {"tool_calls": [{"name": "task_agent", "input": {"query": prompt}}]}
        return {"text": results["task_agent"][0]}

    def spec_responder(messages: Messages, _specs: list[ToolSpec], _sys: str) -> dict[str, Any]:
        prompt, results = latest_turn_prompt_and_results(messages)
        if "write_working_memory" not in results:
            return {
                "tool_calls": [
                    {
                        "name": "write_working_memory",
                        "input": {
                            "key": "marker",
                            "value": prompt,
                            "author": "task_agent",
                        },
                    }
                ]
            }
        return {"text": f"ok:{prompt}"}

    settings = Settings(model_provider="bedrock", storage_backend="memory")
    factory = AgentSystemFactory(
        settings,
        model_factory=StubModelFactory(
            settings,
            orchestrator_responder=orch_responder,
            specialist_responder=spec_responder,
            latency_ms=5.0,
        ),
    )
    app = create_app(settings=settings, factory=factory)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        health = await client.get("/healthz")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        agents = await client.get("/v1/agents")
        assert agents.status_code == 200
        assert [a["name"] for a in agents.json()["subagents"]] == [
            "retrieval_agent",
            "task_agent",
        ]

        async def send(idx: int) -> tuple[str, httpx.Response]:
            marker = f"payload-token-{idx}"
            resp = await client.post(
                "/v1/chat",
                json={
                    "user_id": f"user-{idx % 20}",
                    "session_id": f"sess-{idx}",
                    "request_id": f"req-{idx}",
                    "message": marker,
                },
            )
            return marker, resp

        responses = await asyncio.gather(*(send(i) for i in range(40)))
        for expected_marker, resp in responses:
            assert resp.status_code == 200
            body = resp.json()
            assert body["stop_reason"] == "end_turn"
            assert body["answer"] == f"ok:{expected_marker}"
            assert body["working_memory"]["marker"]["value"] == expected_marker
