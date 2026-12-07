"""Factories for cloud-native Strands Storage and SnapshotSessionManager."""

from __future__ import annotations

from typing import Any, cast

from strands.session import SnapshotSessionManager
from strands.storage import InMemoryStorage, S3Storage, Storage

from multi_agent_setup.config import Settings
from multi_agent_setup.storage.firestore import FirestoreStorage


def create_storage(settings: Settings) -> Storage[Any, Any]:
    """Build the configured Strands Storage backend (memory, dynamodb, firestore, or s3)."""
    backend = settings.storage_backend

    if backend == "memory":
        return InMemoryStorage()

    if backend == "dynamodb":
        if not settings.dynamodb_table_name:
            raise ValueError(
                "MAS_DYNAMODB_TABLE_NAME is required when MAS_STORAGE_BACKEND=dynamodb."
            )
        try:
            from strands_dynamodb_storage import DynamoDBStorage
        except ImportError as exc:
            raise ImportError(
                "strands-dynamodb-storage is required for MAS_STORAGE_BACKEND=dynamodb. "
                "Install with `uv sync --extra aws` or `pip install 'multi-agent-setup[aws]'`."
            ) from exc

        kwargs: dict[str, Any] = {"region_name": settings.aws_region}
        if settings.s3_bucket:
            kwargs["s3_bucket"] = settings.s3_bucket
            kwargs["s3_prefix"] = settings.s3_prefix
        return cast(Storage[Any, Any], DynamoDBStorage(settings.dynamodb_table_name, **kwargs))

    if backend == "firestore":
        return FirestoreStorage(
            collection=settings.firestore_collection,
            project=settings.gcp_project,
            database=settings.firestore_database,
        )

    if backend == "s3":
        if not settings.s3_bucket:
            raise ValueError("MAS_S3_BUCKET is required when MAS_STORAGE_BACKEND=s3.")
        return S3Storage(
            bucket=settings.s3_bucket,
            prefix=settings.s3_prefix,
            region_name=settings.aws_region,
        )

    raise ValueError(f"Unsupported storage_backend: {backend}")


def create_session_manager(
    session_id: str,
    storage: Storage[Any, Any],
) -> SnapshotSessionManager:
    """Create a per-request SnapshotSessionManager backed by the shared Storage singleton."""
    return SnapshotSessionManager(session_id=session_id, storage=storage)
