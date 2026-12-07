"""Pluggable vector RAG knowledge store and user-scoped long-term MemoryStore backends."""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from strands.memory import ExtractionConfig
from strands.memory.types import MemoryEntry, MemoryStore, SearchOptions
from strands.storage import Storage

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@runtime_checkable
class Embedder(Protocol):
    """Embedding backend protocol (swap with Bedrock Titan, Vertex text-embedding-005, etc.)."""

    def embed(self, text: str) -> list[float]: ...


class LocalHybridEmbedder:
    """Zero-dependency L2-normalized feature-hashing embedder over tokens and bigrams."""

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        tokens = _TOKEN_RE.findall(text.lower())
        vec = [0.0] * self.dimensions
        if not tokens:
            return vec

        features = list(tokens)
        features.extend(f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False))

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False))


def _keyword_overlap(query: str, text: str) -> float:
    q_tokens = set(_TOKEN_RE.findall(query.lower()))
    if not q_tokens:
        return 0.0
    t_tokens = set(_TOKEN_RE.findall(text.lower()))
    return len(q_tokens & t_tokens) / len(q_tokens)


@dataclass(slots=True)
class DocumentChunk:
    """Indexed document chunk stored inside VectorKnowledgeStore."""

    doc_id: str
    title: str
    content: str
    source: str = "seed"
    metadata: dict[str, Any] = field(default_factory=dict)
    vector: list[float] = field(default_factory=list)


class VectorKnowledgeStore(MemoryStore):
    """Strands-compatible MemoryStore for Retrieval-Augmented Generation (RAG).

    Implements ``search`` and ``add`` so it can be attached directly to Strands
    ``MemoryManager`` OR queried via a dedicated RAG tool / ``ContextInjector``.
    """

    name: str = "knowledge_base"
    description: str | None = (
        "Authoritative architecture guidelines, cloud deployment rules (AWS Bedrock / GCP Vertex), "
        "SLA latency budgets, and multi-agent operational policies."
    )
    max_search_results: int | None = 5
    writable: bool = True
    extraction: ExtractionConfig | bool | None = None

    def __init__(
        self,
        embedder: Embedder | None = None,
        *,
        seed: bool = True,
    ) -> None:
        self._embedder: Embedder = embedder or LocalHybridEmbedder()
        self._lock = threading.RLock()
        self._chunks: list[DocumentChunk] = []
        if seed:
            self.seed_default_knowledge()

    def seed_default_knowledge(self) -> None:
        """Populate default engineering, SLA, and cloud-scaling reference documents."""
        docs = [
            (
                "Enterprise SLA & Latency Budgets",
                "Enterprise tier workloads (such as acme-prod and globex-eu) require p95 "
                "end-to-end latency under 500ms for cached lookups and under 2500ms for "
                "multi-step agent loops, with error rates below 0.5%. Standard tier workloads "
                "must stay under 80% provisioned RPS capacity headroom; above 80% utilization "
                "triggers proactive horizontal scaling and fallback model routing.",
                "policies/sla-budgets.md",
            ),
            (
                "AWS Bedrock & AgentCore Deployment Architecture",
                "On AWS, Strands agents deploy seamlessly to Amazon Bedrock AgentCore Runtime, "
                "AWS ECS Fargate, or Amazon EKS. Use BedrockModel with prompt caching and "
                "ModelRouter fallback for burst throttling resilience. Persist sessions via "
                "S3Storage, DynamoDB storage, or Bedrock AgentCore Memory while sharing stateless "
                "storage clients across per-request Agent instances.",
                "architecture/aws-deployment.md",
            ),
            (
                "GCP Vertex AI & Cloud Run Scaling Guide",
                "On Google Cloud Platform, initialize GeminiModel with vertexai=True, project, "
                "and regional location. Deploy containerized FastAPI Strands workers to Cloud Run "
                "or GKE with concurrency >= 40 per worker, backed by Cloud SQL (PostgreSQL) or "
                "Firestore implementing Strands' 4-method async Storage protocol.",
                "architecture/gcp-deployment.md",
            ),
            (
                "RAG Integration Patterns in Strands Agents",
                "Strands supports two primary RAG patterns: (1) Agentic RAG via a retrieval tool "
                "inside ExecuteToolStage, where the model decides when and what query to retrieve; "
                "(2) Automatic Pre-Model Injection via ContextInjector or MemoryManager, which "
                "retrieves top-k chunks before InvokeModelStage without an extra tool round-trip. "
                "Hybrid mode combines pre-model injection for baseline grounding with an on-demand "
                "search tool for follow-up refinement.",
                "architecture/rag-patterns.md",
            ),
            (
                "Strands Agent Loop, Hooks, and Middleware",
                "Every Strands agent loop runs BeforeInvocationEvent -> InvokeModelStage -> "
                "AfterModelCallEvent -> BeforeToolsEvent -> ExecuteToolStage -> AfterToolsEvent -> "
                "AfterInvocationEvent. Hooks observe and gate agent state outside middleware; "
                "Middleware wraps individual model and tool calls cleanly using immutable "
                "InvokeModelContext.replace() transformations.",
                "architecture/agent-loop.md",
            ),
        ]
        for title, content, source in docs:
            self.ingest_sync(title=title, content=content, source=source)

    def ingest_sync(
        self,
        *,
        title: str,
        content: str,
        source: str = "manual",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Synchronously index a document chunk into the store."""
        doc_id = f"doc_{uuid.uuid4().hex[:10]}"
        combined = f"{title}\n{content}"
        vector = self._embedder.embed(combined)
        chunk = DocumentChunk(
            doc_id=doc_id,
            title=title,
            content=content,
            source=source,
            metadata={"title": title, "source": source, **(metadata or {})},
            vector=vector,
        )
        with self._lock:
            self._chunks.append(chunk)
        return doc_id

    async def initialize(self) -> None:
        return None

    async def add(self, content: str, metadata: dict[str, Any] | None = None) -> str:
        """Async MemoryStore write method."""
        meta = metadata or {}
        title = str(meta.get("title", "User Knowledge Entry"))
        source = str(meta.get("source", "memory_add"))
        return self.ingest_sync(title=title, content=content, source=source, metadata=meta)

    async def search(
        self,
        query: str,
        options: SearchOptions | None = None,
    ) -> list[MemoryEntry]:
        """Hybrid vector cosine + keyword overlap search returning ranked MemoryEntry items."""
        requested_limit = options.get("max_search_results") if options else None
        limit = requested_limit or self.max_search_results or 3
        query_vec = self._embedder.embed(query)

        with self._lock:
            scored: list[tuple[float, DocumentChunk]] = []
            for chunk in self._chunks:
                vec_sim = _cosine_similarity(query_vec, chunk.vector)
                kw_sim = _keyword_overlap(query, f"{chunk.title} {chunk.content}")
                score = 0.55 * vec_sim + 0.45 * kw_sim
                if score > 0.05:
                    scored.append((score, chunk))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        results: list[MemoryEntry] = []
        for score, chunk in scored[:limit]:
            results.append(
                MemoryEntry(
                    content=f"[{chunk.title}] ({chunk.source}, score={score:.2f}): {chunk.content}",
                    store_name=self.name,
                    metadata={**chunk.metadata, "doc_id": chunk.doc_id, "score": round(score, 4)},
                )
            )
        return results


class ScopedUserMemoryStore(MemoryStore):
    """Long-term per-user MemoryStore backed by the pluggable Strands Storage backend."""

    description: str | None = (
        "Durable cross-session preferences, decisions, and facts scoped to a single user."
    )
    max_search_results: int | None = 5
    writable: bool = True
    extraction: ExtractionConfig | bool | None = None

    def __init__(self, user_id: str, storage: Storage[Any, Any]) -> None:
        self.user_id = user_id
        self.name = f"user_memory_{user_id}"
        self._storage = storage
        self._prefix = f"long_term_memory/{user_id}/"

    async def initialize(self) -> None:
        return None

    async def add(self, content: str, metadata: dict[str, Any] | None = None) -> str:
        """Persist a long-term memory entry for this user into Storage."""
        entry_id = f"mem_{uuid.uuid4().hex[:12]}"
        payload = json.dumps(
            {
                "id": entry_id,
                "user_id": self.user_id,
                "content": content,
                "metadata": metadata or {},
            }
        ).encode("utf-8")
        await self._storage.write(f"{self._prefix}{entry_id}.json", payload)
        return entry_id

    async def search(
        self,
        query: str,
        options: SearchOptions | None = None,
    ) -> list[MemoryEntry]:
        """Search only this user's persisted memories."""
        requested_limit = options.get("max_search_results") if options else None
        limit = requested_limit or self.max_search_results or 5
        keys = await self._storage.list(self._prefix)
        scored: list[tuple[float, dict[str, Any]]] = []

        for key in keys:
            raw = await self._storage.read(key)
            if raw is None:
                continue
            record = json.loads(raw.decode("utf-8"))
            text = str(record.get("content", ""))
            score = _keyword_overlap(query, text) if query.strip() else 1.0
            if score > 0.0 or not query.strip():
                scored.append((score, record))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            MemoryEntry(
                content=str(rec.get("content", "")),
                store_name=self.name,
                metadata={"user_id": self.user_id, **rec.get("metadata", {})},
            )
            for _, rec in scored[:limit]
        ]
