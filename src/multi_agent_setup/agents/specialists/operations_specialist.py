"""Operations & Database specialist subagent definition."""

from __future__ import annotations

import json
from typing import Any

from strands import ToolContext, tool

from multi_agent_setup.agents.registry import SubagentBuildContext, SubagentSpec
from multi_agent_setup.loop.working_memory import (
    get_or_create_working_memory,
    read_working_memory,
    write_working_memory,
)


def _build_operations_tools(ctx: SubagentBuildContext) -> list[Any]:
    repo = ctx.domain_repo

    @tool(context=True)
    async def lookup_tenant_usage(tool_context: ToolContext, tenant_id: str) -> str:
        """Query live tenant throughput, capacity limits, p95 latency, and error rate from the DB.

        Args:
            tenant_id: Tenant identifier such as 'acme-prod', 'globex-eu', or 'initech-dev'.

        Returns:
            JSON string with live metrics and computed utilization percentage.
        """
        wm = get_or_create_working_memory(tool_context.invocation_state)
        wm.record_trace("operations_specialist", "tool", "lookup_tenant_usage", tenant_id=tenant_id)
        metrics = await repo.get_tenant_metrics(tenant_id)
        if metrics is None:
            return json.dumps({"found": False, "tenant_id": tenant_id})

        utilization_pct = round(
            (metrics.current_rps / max(1, metrics.provisioned_rps_limit)) * 100.0, 2
        )
        payload = {
            "found": True,
            **metrics.to_dict(),
            "utilization_pct": utilization_pct,
        }
        return json.dumps(payload)

    @tool(context=True)
    async def list_active_incidents(tool_context: ToolContext, tenant_id: str | None = None) -> str:
        """List active or recent operational incidents from the domain database.

        Args:
            tenant_id: Optional tenant filter; omit to list all incidents.

        Returns:
            JSON array of matching incidents.
        """
        wm = get_or_create_working_memory(tool_context.invocation_state)
        wm.record_trace(
            "operations_specialist",
            "tool",
            "list_active_incidents",
            tenant_id=tenant_id,
        )
        incidents = await repo.list_service_incidents(tenant_id=tenant_id)
        return json.dumps([inc.to_dict() for inc in incidents])

    return [
        lookup_tenant_usage,
        list_active_incidents,
        read_working_memory,
        write_working_memory,
    ]


def build_operations_specialist_spec() -> SubagentSpec:
    """Construct the declarative SubagentSpec for the Operations & DB specialist."""
    return SubagentSpec(
        name="operations_specialist",
        description=(
            "Queries the operational domain database for tenant RPS utilization, latency metrics, "
            "capacity headroom, cloud region, and active service incidents."
        ),
        routing_hint=(
            "Tenant usage metrics, RPS load, capacity headroom, error rates, latency telemetry, "
            "or active service incidents."
        ),
        system_prompt=(
            "You are operations_specialist, a focused telemetry and database expert.\n"
            "Use lookup_tenant_usage and list_active_incidents to inspect live database records, "
            "and store structured snapshots in SharedWorkingMemory via write_working_memory."
        ),
        tools_builder=_build_operations_tools,
    )
