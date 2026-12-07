"""Pluggable operational domain database repository for the Operations Specialist."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import aiosqlite


@dataclass(slots=True)
class TenantMetrics:
    """Operational telemetry snapshot for a tenant workload."""

    tenant_id: str
    tier: str
    current_rps: int
    provisioned_rps_limit: int
    p95_latency_ms: float
    error_rate_pct: float
    cloud_region: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ServiceIncident:
    """Active or recent service incident linked to a tenant or region."""

    incident_id: str
    tenant_id: str
    severity: str
    summary: str
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class DomainRepository(Protocol):
    """Repository abstraction so agents are decoupled from DynamoDB/Firestore/Postgres/SQLite."""

    async def get_tenant_metrics(self, tenant_id: str) -> TenantMetrics | None: ...

    async def list_service_incidents(
        self, tenant_id: str | None = None
    ) -> list[ServiceIncident]: ...

    async def upsert_tenant_metrics(self, metrics: TenantMetrics) -> None: ...


DEFAULT_TENANTS: list[TenantMetrics] = [
    TenantMetrics(
        tenant_id="acme-prod",
        tier="enterprise",
        current_rps=840,
        provisioned_rps_limit=1000,
        p95_latency_ms=420.0,
        error_rate_pct=0.12,
        cloud_region="aws:us-east-1",
    ),
    TenantMetrics(
        tenant_id="globex-eu",
        tier="enterprise",
        current_rps=610,
        provisioned_rps_limit=1200,
        p95_latency_ms=310.0,
        error_rate_pct=0.04,
        cloud_region="gcp:europe-west1",
    ),
    TenantMetrics(
        tenant_id="initech-dev",
        tier="standard",
        current_rps=95,
        provisioned_rps_limit=150,
        p95_latency_ms=590.0,
        error_rate_pct=0.65,
        cloud_region="aws:us-west-2",
    ),
]

DEFAULT_INCIDENTS: list[ServiceIncident] = [
    ServiceIncident(
        incident_id="INC-2041",
        tenant_id="acme-prod",
        severity="sev3",
        summary=(
            "Elevated Bedrock model throttling burst on peak batch window; "
            "fallback router active."
        ),
        status="monitoring",
    ),
    ServiceIncident(
        incident_id="INC-2045",
        tenant_id="initech-dev",
        severity="sev2",
        summary="RAG vector query latency spike above 500ms budget due to cold cache.",
        status="open",
    ),
]


class InMemoryDomainRepository:
    """Thread-safe/async in-memory domain repository for unit tests and ephemeral runs."""

    def __init__(self, *, seed: bool = True) -> None:
        self._tenants: dict[str, TenantMetrics] = {}
        self._incidents: list[ServiceIncident] = []
        if seed:
            for t in DEFAULT_TENANTS:
                self._tenants[t.tenant_id] = t
            self._incidents.extend(DEFAULT_INCIDENTS)

    async def get_tenant_metrics(self, tenant_id: str) -> TenantMetrics | None:
        return self._tenants.get(tenant_id)

    async def list_service_incidents(self, tenant_id: str | None = None) -> list[ServiceIncident]:
        if tenant_id is None:
            return list(self._incidents)
        return [i for i in self._incidents if i.tenant_id == tenant_id]

    async def upsert_tenant_metrics(self, metrics: TenantMetrics) -> None:
        self._tenants[metrics.tenant_id] = metrics


class SqliteDomainRepository:
    """Async SQLite repository implementing DomainRepository with WAL concurrency."""

    def __init__(
        self,
        db_path: str | os.PathLike[str] = "./.data/domain_ops.db",
        *,
        seed: bool = True,
    ) -> None:
        self.db_path = str(db_path)
        self._seed = seed
        self._initialized = False
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

    async def _connect(self) -> aiosqlite.Connection:
        conn = await aiosqlite.connect(self.db_path, timeout=15.0)
        if not self._initialized:
            await conn.execute("PRAGMA journal_mode=WAL;")
            await conn.execute("PRAGMA synchronous=NORMAL;")
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tenant_metrics (
                    tenant_id TEXT PRIMARY KEY,
                    tier TEXT NOT NULL,
                    current_rps INTEGER NOT NULL,
                    provisioned_rps_limit INTEGER NOT NULL,
                    p95_latency_ms REAL NOT NULL,
                    error_rate_pct REAL NOT NULL,
                    cloud_region TEXT NOT NULL
                )
                """
            )
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS service_incidents (
                    incident_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )
            if self._seed:
                async with conn.execute("SELECT COUNT(*) FROM tenant_metrics") as cur:
                    row = await cur.fetchone()
                    if row is not None and row[0] == 0:
                        for t in DEFAULT_TENANTS:
                            await conn.execute(
                                """
                                INSERT OR IGNORE INTO tenant_metrics (
                                    tenant_id, tier, current_rps, provisioned_rps_limit,
                                    p95_latency_ms, error_rate_pct, cloud_region
                                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    t.tenant_id,
                                    t.tier,
                                    t.current_rps,
                                    t.provisioned_rps_limit,
                                    t.p95_latency_ms,
                                    t.error_rate_pct,
                                    t.cloud_region,
                                ),
                            )
                        for inc in DEFAULT_INCIDENTS:
                            await conn.execute(
                                """
                                INSERT OR IGNORE INTO service_incidents (
                                    incident_id, tenant_id, severity, summary, status
                                ) VALUES (?, ?, ?, ?, ?)
                                """,
                                (
                                    inc.incident_id,
                                    inc.tenant_id,
                                    inc.severity,
                                    inc.summary,
                                    inc.status,
                                ),
                            )
            await conn.commit()
            self._initialized = True
        return conn

    async def get_tenant_metrics(self, tenant_id: str) -> TenantMetrics | None:
        conn = await self._connect()
        try:
            async with conn.execute(
                """
                SELECT tenant_id, tier, current_rps, provisioned_rps_limit,
                       p95_latency_ms, error_rate_pct, cloud_region
                FROM tenant_metrics WHERE tenant_id = ?
                """,
                (tenant_id,),
            ) as cursor:
                row = await cursor.fetchone()
                if row is None:
                    return None
                return TenantMetrics(
                    tenant_id=str(row[0]),
                    tier=str(row[1]),
                    current_rps=int(row[2]),
                    provisioned_rps_limit=int(row[3]),
                    p95_latency_ms=float(row[4]),
                    error_rate_pct=float(row[5]),
                    cloud_region=str(row[6]),
                )
        finally:
            await conn.close()

    async def list_service_incidents(self, tenant_id: str | None = None) -> list[ServiceIncident]:
        conn = await self._connect()
        try:
            if tenant_id is None:
                sql = (
                    "SELECT incident_id, tenant_id, severity, summary, status "
                    "FROM service_incidents ORDER BY incident_id ASC"
                )
                params: tuple[Any, ...] = ()
            else:
                sql = (
                    "SELECT incident_id, tenant_id, severity, summary, status "
                    "FROM service_incidents WHERE tenant_id = ? ORDER BY incident_id ASC"
                )
                params = (tenant_id,)

            async with conn.execute(sql, params) as cursor:
                rows = await cursor.fetchall()
                return [
                    ServiceIncident(
                        incident_id=str(r[0]),
                        tenant_id=str(r[1]),
                        severity=str(r[2]),
                        summary=str(r[3]),
                        status=str(r[4]),
                    )
                    for r in rows
                ]
        finally:
            await conn.close()

    async def upsert_tenant_metrics(self, metrics: TenantMetrics) -> None:
        conn = await self._connect()
        try:
            await conn.execute(
                """
                INSERT INTO tenant_metrics (
                    tenant_id, tier, current_rps, provisioned_rps_limit,
                    p95_latency_ms, error_rate_pct, cloud_region
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id) DO UPDATE SET
                    tier = excluded.tier,
                    current_rps = excluded.current_rps,
                    provisioned_rps_limit = excluded.provisioned_rps_limit,
                    p95_latency_ms = excluded.p95_latency_ms,
                    error_rate_pct = excluded.error_rate_pct,
                    cloud_region = excluded.cloud_region
                """,
                (
                    metrics.tenant_id,
                    metrics.tier,
                    metrics.current_rps,
                    metrics.provisioned_rps_limit,
                    metrics.p95_latency_ms,
                    metrics.error_rate_pct,
                    metrics.cloud_region,
                ),
            )
            await conn.commit()
        finally:
            await conn.close()
