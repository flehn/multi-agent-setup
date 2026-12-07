"""Factories for constructing pluggable Storage, SnapshotSessionManager, and DomainRepository."""

from __future__ import annotations

from typing import Any

from strands.session import SnapshotSessionManager
from strands.storage import InMemoryStorage, LocalFileStorage, S3Storage, Storage

from multi_agent_setup.config import Settings
from multi_agent_setup.persistence.domain_db import (
    DomainRepository,
    InMemoryDomainRepository,
    SqliteDomainRepository,
)
from multi_agent_setup.persistence.sqlite_storage import SqliteDocumentStorage


def create_storage(settings: Settings) -> Storage[Any, Any]:
    """Build the configured Strands Storage backend."""
    backend = settings.storage_backend

    if backend == "memory":
        return InMemoryStorage()

    if backend == "file":
        return LocalFileStorage(base_dir=settings.storage_path)

    if backend == "sqlite":
        return SqliteDocumentStorage(db_path=settings.storage_path)

    if backend == "s3":
        if not settings.s3_bucket:
            raise ValueError("MAS_S3_BUCKET is required when MAS_STORAGE_BACKEND=s3.")
        return S3Storage(
            bucket=settings.s3_bucket,
            prefix=settings.s3_prefix,
            region_name=settings.aws_region,
        )

    raise ValueError(f"Unsupported storage_backend: {backend}")


def create_session_manager(session_id: str, storage: Storage[Any, Any]) -> SnapshotSessionManager:
    """Create a per-request SnapshotSessionManager backed by the shared Storage singleton."""
    return SnapshotSessionManager(session_id=session_id, storage=storage)


def create_domain_repository(settings: Settings) -> DomainRepository:
    """Build the operational domain database repository."""
    if settings.storage_backend == "memory":
        return InMemoryDomainRepository(seed=True)
    return SqliteDomainRepository(db_path=settings.domain_db_path, seed=True)
