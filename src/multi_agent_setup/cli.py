"""Interactive learning CLI, concurrency benchmark, and Strands MCP verification tool."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from strands import tool

from multi_agent_setup.agents.orchestrator import AgentSystemFactory
from multi_agent_setup.agents.registry import SubagentSpec
from multi_agent_setup.config import Settings
from multi_agent_setup.mcp_integration.strands_mcp import create_strands_docs_mcp_client


def _build_demo_settings(data_dir: Path) -> Settings:
    return Settings(
        model_provider="scripted",
        storage_backend="sqlite",
        storage_path=str(data_dir / "mas_storage.db"),
        domain_db_path=str(data_dir / "domain_ops.db"),
        rag_mode="hybrid",
    )


def _print_trace(title: str, trace: list[Any]) -> None:
    print(f"\n=== {title} ({len(trace)} events) ===")
    for idx, entry in enumerate(trace, start=1):
        details = json.dumps(entry.details, default=str) if entry.details else "{}"
        print(
            f"  {idx:02d}. +{entry.timestamp_ms:6.2f}ms | "
            f"{entry.agent_name:<21} | {entry.layer:<10} | "
            f"{entry.event_name:<24} | {details}"
        )


async def _run_walkthrough(data_dir: Path) -> int:
    settings = _build_demo_settings(data_dir)
    factory = AgentSystemFactory(settings)

    print("Active Subagents (initial):", [s.name for s in factory.registry.list_specs()])
    print("\n--- Turn 1: Dual-specialist orchestration (DB + RAG + SharedWorkingMemory) ---")
    turn1 = await factory.invoke(
        "Check tenant acme-prod current metrics and capacity headroom against our enterprise "
        "SLA policy and AWS scaling rules.",
        user_id="learner-1",
        session_id="demo-session",
        request_id="req-turn-1",
    )
    print(f"Stop Reason: {turn1.stop_reason}")
    print(f"Answer:\n{turn1.answer}")
    print(f"\nShared Working Memory Keys: {list(turn1.working_memory.keys())}")
    _print_trace("Turn 1 Agent Loop Event Timeline", turn1.loop_trace)

    print("\n--- Turn 2: Restore session from SQLite + Add 3rd specialist at runtime ---")
    factory2 = AgentSystemFactory(settings)

    @tool
    def check_compliance_controls(query: str) -> str:
        """Verify encryption, PII redaction, and IAM boundary controls."""
        return json.dumps(
            {
                "pii_redaction": "enabled",
                "kms_encryption": "enforced",
                "iam_least_privilege": "verified",
                "scope": query,
            }
        )

    factory2.registry.register(
        SubagentSpec(
            name="security_auditor",
            description="Audits security compliance, PII redaction, encryption, and IAM posture.",
            routing_hint="Security audits, compliance, PII redaction, encryption, or IAM posture.",
            system_prompt=(
                "You are security_auditor. Inspect security controls and report compliance."
            ),
            tools_builder=lambda _ctx: [check_compliance_controls],
        )
    )
    print("Active Subagents (after runtime add):", [s.name for s in factory2.registry.list_specs()])

    rebuilt_agent = factory2.build_orchestrator(user_id="learner-1", session_id="demo-session")
    print(f"Restored messages from SQLite SnapshotSessionManager: {len(rebuilt_agent.messages)}")

    turn2 = await factory2.invoke(
        "Run a security compliance audit for tenant acme-prod.",
        user_id="learner-1",
        session_id="demo-session",
        request_id="req-turn-2",
    )
    print(f"Turn 2 Stop Reason: {turn2.stop_reason}")
    print(f"Turn 2 Answer:\n{turn2.answer}")
    _print_trace("Turn 2 Agent Loop Event Timeline", turn2.loop_trace)
    return 0


async def _run_benchmark(total_requests: int, data_dir: Path) -> int:
    settings = _build_demo_settings(data_dir)
    factory = AgentSystemFactory(settings)

    async def run_one(idx: int) -> tuple[float, str, dict[str, Any]]:
        tenant = ("acme-prod", "globex-eu", "initech-dev")[idx % 3]
        user_id = f"bench-user-{idx % 10}"
        session_id = f"bench-sess-{idx}"
        started = time.perf_counter()
        out = await factory.invoke(
            f"Check tenant {tenant} usage metrics and enterprise SLA policy.",
            user_id=user_id,
            session_id=session_id,
            request_id=f"bench-req-{idx}",
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return elapsed_ms, tenant, out.working_memory

    wall_start = time.perf_counter()
    results = await asyncio.gather(*(run_one(i) for i in range(total_requests)))
    wall_s = time.perf_counter() - wall_start

    latencies = sorted(r[0] for r in results)
    p50 = statistics.median(latencies)
    p95_idx = min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1)
    p95 = latencies[p95_idx]

    # Verify strict per-request working-memory tenant isolation
    cross_talk = 0
    for _, expected_tenant, wm in results:
        snap = wm.get("tenant_ops_snapshot", {}).get("value", {})
        if isinstance(snap, str):
            snap = json.loads(snap)
        if snap.get("tenant_id") != expected_tenant:
            cross_talk += 1

    print(
        f"Benchmark complete: requests={total_requests} wall_time={wall_s:.3f}s "
        f"throughput={total_requests / max(wall_s, 1e-6):.1f} req/s "
        f"p50={p50:.2f}ms p95={p95:.2f}ms cross_talk_errors={cross_talk}"
    )
    return 1 if cross_talk > 0 else 0


def _verify_strands_mcp() -> int:
    client = create_strands_docs_mcp_client()
    with client:
        tools = client.list_tools_sync()
        names = sorted(t.tool_name for t in tools)
        print("Strands MCP discovered tools:", names)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="multi-agent-demo",
        description=(
            "Explore the Strands multi-agent loop, benchmark concurrency, or verify Strands MCP."
        ),
    )
    parser.add_argument(
        "--benchmark",
        type=int,
        default=0,
        metavar="N",
        help="Run N concurrent requests and print throughput/p50/p95 latency.",
    )
    parser.add_argument(
        "--verify-strands-mcp",
        action="store_true",
        help="Connect Strands MCPClient to strands-agents-mcp-server and list tools.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional directory for SQLite databases (defaults to a clean temp dir).",
    )
    args = parser.parse_args(argv)

    if args.verify_strands_mcp:
        return _verify_strands_mcp()

    if args.data_dir is not None:
        args.data_dir.mkdir(parents=True, exist_ok=True)
        if args.benchmark > 0:
            return asyncio.run(_run_benchmark(args.benchmark, args.data_dir))
        return asyncio.run(_run_walkthrough(args.data_dir))

    with tempfile.TemporaryDirectory(prefix="mas-demo-") as tmp:
        tmp_path = Path(tmp)
        if args.benchmark > 0:
            return asyncio.run(_run_benchmark(args.benchmark, tmp_path))
        return asyncio.run(_run_walkthrough(tmp_path))


if __name__ == "__main__":
    raise SystemExit(main())
