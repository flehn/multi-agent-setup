"""Concurrency load tests for FastAPI endpoint and verification of Strands MCP integration."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from multi_agent_setup.api.app import create_app
from multi_agent_setup.config import Settings
from multi_agent_setup.mcp_integration.strands_mcp import create_strands_docs_mcp_client


async def test_api_high_concurrency_and_session_isolation(tmp_path: Path) -> None:
    settings = Settings(
        model_provider="scripted",
        storage_backend="sqlite",
        storage_path=str(tmp_path / "api_storage.db"),
        domain_db_path=str(tmp_path / "api_domain.db"),
        rag_mode="hybrid",
        scripted_latency_ms=5.0,
    )
    app = create_app(settings=settings)
    transport = httpx.ASGITransport(app=app)

    tenants = ("acme-prod", "globex-eu", "initech-dev")

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        health = await client.get("/healthz")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        agents_resp = await client.get("/v1/agents")
        assert agents_resp.status_code == 200
        names = [a["name"] for a in agents_resp.json()["subagents"]]
        assert names == ["knowledge_specialist", "operations_specialist"]

        async def send_chat(idx: int) -> tuple[str, httpx.Response]:
            tenant = tenants[idx % len(tenants)]
            user_id = f"user-{idx % 20}"
            session_id = f"sess-{idx}"
            resp = await client.post(
                "/v1/chat",
                json={
                    "user_id": user_id,
                    "session_id": session_id,
                    "request_id": f"req-{idx}",
                    "message": (
                        f"Check tenant {tenant} usage metrics against our enterprise SLA policy."
                    ),
                },
            )
            return tenant, resp

        responses = await asyncio.gather(*(send_chat(i) for i in range(40)))

        for expected_tenant, resp in responses:
            assert resp.status_code == 200
            body = resp.json()
            assert body["stop_reason"] == "end_turn"
            assert expected_tenant in body["answer"]
            snap = body["working_memory"]["tenant_ops_snapshot"]["value"]
            if isinstance(snap, str):
                snap = json.loads(snap)
            assert snap["tenant_id"] == expected_tenant


def test_strands_mcp_client_discovers_official_tools() -> None:
    mcp_client = create_strands_docs_mcp_client()
    with mcp_client:
        tools = mcp_client.list_tools_sync()
        tool_names = {t.tool_name for t in tools}
    assert {"search_docs", "fetch_doc", "find_integrations"} <= tool_names
