"""Tests for SubagentRegistry extensibility, SharedWorkingMemory, and delegation."""

from __future__ import annotations

import json
from pathlib import Path

from strands import tool

from multi_agent_setup.agents.orchestrator import AgentSystemFactory
from multi_agent_setup.agents.registry import SubagentRegistry, SubagentSpec
from multi_agent_setup.config import Settings


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        model_provider="scripted",
        storage_backend="sqlite",
        storage_path=str(tmp_path / "storage.db"),
        domain_db_path=str(tmp_path / "domain.db"),
        rag_mode="hybrid",
    )


async def test_dynamic_subagent_registration_and_removal(tmp_path: Path) -> None:
    factory = AgentSystemFactory(_make_settings(tmp_path))

    # Default 2 specialists
    initial_names = [s.name for s in factory.registry.list_specs()]
    assert initial_names == ["knowledge_specialist", "operations_specialist"]

    @tool
    def check_iam_posture(target: str) -> str:
        """Inspect IAM policies and PII redaction status."""
        return json.dumps({"target": target, "iam_status": "compliant", "pii_redaction": True})

    # Add 3rd specialist dynamically without touching orchestrator code
    factory.registry.register(
        SubagentSpec(
            name="security_auditor",
            description="Audits security compliance, PII redaction, and IAM posture.",
            routing_hint="Security compliance, IAM posture, and PII redaction.",
            system_prompt="You are security_auditor. Check IAM posture and report.",
            tools_builder=lambda _ctx: [check_iam_posture],
        )
    )

    orch = factory.build_orchestrator(user_id="u-reg", session_id="s-reg")
    assert "security_auditor" in (orch.system_prompt or "")

    out = await factory.invoke(
        "Run a security compliance audit on IAM posture.",
        user_id="u-reg",
        session_id="s-reg",
    )
    assert out.stop_reason == "end_turn"
    assert "security_auditor" in out.answer
    assert "compliant" in out.answer

    # Unregister 3rd specialist cleanly
    assert factory.registry.unregister("security_auditor") is True
    assert factory.registry.unregister("security_auditor") is False
    orch_after = factory.build_orchestrator(user_id="u-reg", session_id="s-reg")
    assert "security_auditor" not in orch_after.tool_names
    orch_fresh = factory.build_orchestrator(user_id="u-reg", session_id="s-reg-fresh")
    assert "security_auditor" not in (orch_fresh.system_prompt or "")


async def test_shared_working_memory_cross_specialist_handoff(tmp_path: Path) -> None:
    factory = AgentSystemFactory(_make_settings(tmp_path))
    out = await factory.invoke(
        "Check tenant acme-prod usage metrics and explain how our enterprise SLA policy applies.",
        user_id="u-wm",
        session_id="s-wm",
    )

    assert out.stop_reason == "end_turn"
    assert "tenant_ops_snapshot" in out.working_memory
    assert "knowledge_guidance" in out.working_memory
    assert out.working_memory["tenant_ops_snapshot"]["author"] == "operations_specialist"
    assert out.working_memory["knowledge_guidance"]["author"] == "knowledge_specialist"
    # Verify knowledge_specialist actually read operations_specialist's SharedWorkingMemory
    assert "Observed Shared Working Memory" in out.answer
    assert "acme-prod" in out.answer


async def test_direct_delegation_mode(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    registry = SubagentRegistry()

    @tool
    def fetch_invoice(query: str) -> str:
        """Fetch raw billing invoice payload."""
        return json.dumps({"invoice_id": "INV-9001", "amount_usd": 149.0, "query": query})

    registry.register(
        SubagentSpec(
            name="billing_delegate",
            description="Handles billing invoice lookups directly via delegation.",
            routing_hint="Billing, invoices, and refunds.",
            system_prompt="You are billing_delegate.",
            tools_builder=lambda _ctx: [fetch_invoice],
            delegate=True,
        )
    )

    factory = AgentSystemFactory(settings, registry=registry)
    out = await factory.invoke(
        "Show billing invoice INV-9001",
        user_id="u-del",
        session_id="s-del",
    )
    assert out.stop_reason == "end_turn"
    # Direct delegation passes the specialist's answer straight back without orchestrator wrapper
    assert not out.answer.startswith("Orchestrated multi-agent response:")
    assert "INV-9001" in out.answer
