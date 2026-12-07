"""SQLite-backed document storage implementing Strands' 4-method Storage protocol.

This serves both as a zero-dependency durable local/container store AND as the concrete
blueprint for plugging in NoSQL/SQL cloud databases:
  - AWS DynamoDB: map `key` -> partition/sort key (`PK`/`SK`), `data` -> binary attribute `payload`.
  - GCP Firestore: map `key` -> document path, `data` -> bytes field `payload`.
  - PostgreSQL / MongoDB: map `key` -> unique indexed text/string field, `data` -> BYTEA / Binary.
"""

from __future__ import annotations

import builtins
import os
from pathlib import Path
from typing import Any

import aiosqlite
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


class SqliteDocumentStorage:
    """Async SQLite key-value blob store conforming to ``strands.storage.Storage``."""

    def __init__(self, db_path: str | os.PathLike[str] = "./.data/mas_storage.db") -> None:
        self.db_path = str(db_path)
        self._schema_initialized = False
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

    async def _connect(self) -> aiosqlite.Connection:
        conn = await aiosqlite.connect(self.db_path, timeout=15.0)
        if not self._schema_initialized:
            await conn.execute("PRAGMA journal_mode=WAL;")
            await conn.execute("PRAGMA synchronous=NORMAL;")
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS strands_documents (
                    doc_key TEXT PRIMARY KEY,
                    payload BLOB NOT NULL,
                    updated_at REAL NOT NULL DEFAULT (unixepoch('now'))
                )
                """
            )
            await conn.commit()
            self._schema_initialized = True
        return conn

    async def write(self, key: str, data: bytes) -> None:
        """Persist raw bytes under key, overwriting any existing record."""
        normalized = _normalize_key(key)
        conn = await self._connect()
        try:
            await conn.execute(
                """
                INSERT INTO strands_documents (doc_key, payload, updated_at)
                VALUES (?, ?, unixepoch('now'))
                ON CONFLICT(doc_key) DO UPDATE SET
                    payload = excluded.payload,
                    updated_at = excluded.updated_at
                """,
                (normalized, bytes(data)),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def read(self, key: str) -> bytes | None:
        """Retrieve raw bytes stored at key, or None if missing."""
        normalized = _normalize_key(key)
        conn = await self._connect()
        try:
            async with conn.execute(
                "SELECT payload FROM strands_documents WHERE doc_key = ?",
                (normalized,),
            ) as cursor:
                row = await cursor.fetchone()
                return bytes(row[0]) if row is not None else None
        finally:
            await conn.close()

    async def delete(self, key: str) -> None:
        """Delete key if present (idempotent)."""
        normalized = _normalize_key(key)
        conn = await self._connect()
        try:
            await conn.execute(
                "DELETE FROM strands_documents WHERE doc_key = ?",
                (normalized,),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def list(self, query: str = "") -> builtins.list[str]:
        """List all keys matching the prefix sorted ascending."""
        prefix = _normalize_prefix(query)
        conn = await self._connect()
        try:
            if not prefix:
                sql = "SELECT doc_key FROM strands_documents ORDER BY doc_key ASC"
                params: tuple[Any, ...] = ()
            else:
                escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                sql = (
                    "SELECT doc_key FROM strands_documents "
                    "WHERE doc_key LIKE ? ESCAPE '\\' ORDER BY doc_key ASC"
                )
                params = (f"{escaped}%",)

            async with conn.execute(sql, params) as cursor:
                rows = await cursor.fetchall()
                return [str(r[0]) for r in rows]
        finally:
            await conn.close()

    async def search(self, query: str) -> builtins.list[StorageSearchResult]:
        """Search documents using Strands' keyword search strategy."""
        return await KeywordSearchStrategy().search(self, query)
