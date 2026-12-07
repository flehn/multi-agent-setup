"""Google Cloud Firestore implementation of Strands' async Storage protocol."""

from __future__ import annotations

import builtins
import urllib.parse
from typing import Any

from strands.storage.search import KeywordSearchStrategy
from strands.storage.storage import StorageSearchResult


def _normalize_key(key: str) -> str:
    cleaned = "/".join(part for part in key.replace("\\", "/").split("/") if part)
    if ".." in cleaned.split("/"):
        raise ValueError(f"Invalid storage key containing '..': {key!r}")
    if not cleaned:
        raise ValueError("Storage key cannot be empty")
    return cleaned


def _normalize_prefix(prefix: str) -> str:
    if not prefix:
        return ""
    cleaned = "/".join(part for part in prefix.replace("\\", "/").split("/") if part)
    if ".." in cleaned.split("/"):
        raise ValueError(f"Invalid storage prefix containing '..': {prefix!r}")
    return f"{cleaned}/" if prefix.endswith("/") and cleaned else cleaned


class FirestoreStorage:
    """Async Google Cloud Firestore backend conforming to ``strands.storage.Storage``."""

    def __init__(
        self,
        collection: str = "strands_storage",
        *,
        project: str | None = None,
        database: str | None = None,
        client: Any = None,
    ) -> None:
        self.collection = collection
        self.project = project
        self.database = database
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from google.cloud import firestore
        except ImportError as exc:
            raise ImportError(
                "google-cloud-firestore is required for MAS_STORAGE_BACKEND=firestore. "
                "Install with `uv sync --extra gcp` or `pip install 'multi-agent-setup[gcp]'`."
            ) from exc

        kwargs: dict[str, Any] = {}
        if self.project:
            kwargs["project"] = self.project
        if self.database:
            kwargs["database"] = self.database
        self._client = firestore.AsyncClient(**kwargs)
        return self._client

    @staticmethod
    def _doc_id(normalized_key: str) -> str:
        # Percent-encode '/' so nested keys map safely to single-collection Firestore doc IDs.
        return urllib.parse.quote(normalized_key, safe="")

    async def write(self, key: str, data: bytes) -> None:
        """Persist raw bytes under key in Firestore."""
        normalized = _normalize_key(key)
        col = self._get_client().collection(self.collection)
        doc_ref = col.document(self._doc_id(normalized))
        await doc_ref.set({"key": normalized, "payload": bytes(data)})

    async def read(self, key: str) -> bytes | None:
        """Retrieve raw bytes stored at key, or None if absent."""
        normalized = _normalize_key(key)
        col = self._get_client().collection(self.collection)
        snap = await col.document(self._doc_id(normalized)).get()
        if not snap.exists:
            return None
        doc = snap.to_dict() or {}
        payload = doc.get("payload")
        return bytes(payload) if payload is not None else None

    async def delete(self, key: str) -> None:
        """Delete key if present (idempotent)."""
        normalized = _normalize_key(key)
        col = self._get_client().collection(self.collection)
        await col.document(self._doc_id(normalized)).delete()

    async def list(self, query: str = "") -> builtins.list[str]:
        """List all keys matching the prefix sorted ascending."""
        prefix = _normalize_prefix(query)
        col = self._get_client().collection(self.collection)
        if prefix:
            from google.cloud.firestore_v1.base_query import FieldFilter

            q = (
                col.where(filter=FieldFilter("key", ">=", prefix))
                .where(filter=FieldFilter("key", "<", f"{prefix}\uf8ff"))
                .order_by("key")
            )
        else:
            q = col.order_by("key")

        keys: builtins.list[str] = []
        async for snap in q.stream():
            doc = snap.to_dict() or {}
            key_val = doc.get("key")
            if isinstance(key_val, str):
                keys.append(key_val)
        return keys

    async def search(self, query: str) -> builtins.list[StorageSearchResult]:
        """Search documents using Strands' keyword search strategy."""
        return await KeywordSearchStrategy().search(self, query)
