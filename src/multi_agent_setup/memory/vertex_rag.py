"""Google Cloud Vertex AI RAG Engine MemoryStore implementation for Strands Agents."""

from __future__ import annotations

import asyncio
import os
import re
from collections.abc import Callable
from typing import Any

import httpx
from strands.memory import ExtractionConfig
from strands.memory.types import MemoryEntry, MemoryStore, SearchOptions

_CORPUS_RESOURCE_RE = re.compile(
    r"^projects/(?P<project>[^/]+)/locations/(?P<location>[^/]+)/ragCorpora/(?P<corpus>[^/]+)$"
)


class VertexRagMemoryStore(MemoryStore):
    """Read-only Strands MemoryStore querying Vertex AI RAG Engine ``retrieveContexts``."""

    writable: bool = False
    extraction: ExtractionConfig | bool | None = None

    def __init__(
        self,
        *,
        rag_corpus: str,
        project: str | None = None,
        location: str = "us-central1",
        name: str = "vertex_rag",
        description: str | None = (
            "Managed knowledge base backed by Google Cloud Vertex AI RAG Engine."
        ),
        max_search_results: int | None = 5,
        http_client: httpx.AsyncClient | None = None,
        token_provider: Callable[[], str] | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.max_search_results = max_search_results
        self._http_client = http_client
        self._token_provider = token_provider

        match = _CORPUS_RESOURCE_RE.match(rag_corpus)
        if match:
            self._project = project or match.group("project")
            self._location = match.group("location")
            self._full_corpus = rag_corpus
        else:
            resolved_project = project or os.getenv("GOOGLE_CLOUD_PROJECT")
            if not resolved_project:
                raise ValueError(
                    "MAS_GCP_PROJECT (or full corpus resource path) is required "
                    "for VertexRagMemoryStore."
                )
            self._project = resolved_project
            self._location = location
            self._full_corpus = (
                f"projects/{resolved_project}/locations/{location}/ragCorpora/{rag_corpus}"
            )

    async def _get_access_token(self) -> str:
        if self._token_provider is not None:
            return self._token_provider()

        try:
            import google.auth
            from google.auth.transport.requests import Request
        except ImportError as exc:
            raise ImportError(
                "google-auth is required for VertexRagMemoryStore. "
                "Install with `uv sync --extra gcp` or `pip install 'multi-agent-setup[gcp]'`."
            ) from exc

        def _refresh() -> str:
            creds, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            if not creds.valid:
                creds.refresh(Request())
            if not creds.token:
                raise RuntimeError("Failed to obtain Google Cloud ADC access token.")
            return str(creds.token)

        return await asyncio.to_thread(_refresh)

    async def search(
        self,
        query: str,
        options: SearchOptions | None = None,
    ) -> list[MemoryEntry]:
        """Retrieve relevant context chunks from Vertex AI RAG Engine."""
        requested_limit = options.get("max_search_results") if options else None
        limit = requested_limit or self.max_search_results or 5

        token = await self._get_access_token()
        url = (
            f"https://{self._location}-aiplatform.googleapis.com/v1/"
            f"projects/{self._project}/locations/{self._location}:retrieveContexts"
        )
        payload: dict[str, Any] = {
            "vertex_rag_store": {
                "rag_resources": [{"rag_corpus": self._full_corpus}],
            },
            "query": {
                "text": query,
                "rag_retrieval_config": {"top_k": limit},
            },
        }
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

        if self._http_client is not None:
            response = await self._http_client.post(url, json=payload, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=15.0) as client:
                response = await client.post(url, json=payload, headers=headers)

        response.raise_for_status()
        data = response.json()
        contexts = data.get("contexts", {}).get("contexts", [])

        entries: list[MemoryEntry] = []
        for item in contexts[:limit]:
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            source_uri = item.get("sourceUri") or item.get("sourceDisplayName")
            content = f"[{source_uri}] {text}" if source_uri else text
            meta: dict[str, Any] = {}
            if source_uri:
                meta["source_uri"] = source_uri
            if "distance" in item:
                meta["distance"] = item["distance"]
            if "score" in item:
                meta["score"] = item["score"]
            entries.append(MemoryEntry(content=content, store_name=self.name, metadata=meta))
        return entries
