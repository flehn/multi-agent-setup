"""Tests for DynamoDB, Firestore, S3 storage wiring and Bedrock KB / Vertex AI RAG Memory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock

import httpx
from strands import Agent
from strands.memory.types import SearchOptions
from strands.storage import InMemoryStorage, S3Storage, Storage
from strands.vended_memory_stores.bedrock_knowledge_base import BedrockKnowledgeBaseStore
from strands.vended_memory_stores.file_memory_store import FileMemoryStore

from multi_agent_setup.config import Settings
from multi_agent_setup.memory.factory import (
    create_knowledge_memory_manager,
    create_user_memory_manager,
)
from multi_agent_setup.memory.vertex_rag import VertexRagMemoryStore
from multi_agent_setup.storage.factory import create_session_manager, create_storage
from multi_agent_setup.storage.firestore import FirestoreStorage
from tests.conftest import SequenceStubModel


@dataclass
class _FakeSnap:
    id: str
    data: dict[str, Any] | None

    @property
    def exists(self) -> bool:
        return self.data is not None

    def to_dict(self) -> dict[str, Any] | None:
        return self.data


class _FakeDocRef:
    def __init__(self, store: dict[str, dict[str, Any]], doc_id: str) -> None:
        self._store = store
        self._doc_id = doc_id

    async def set(self, data: dict[str, Any]) -> None:
        self._store[self._doc_id] = dict(data)

    async def get(self) -> _FakeSnap:
        return _FakeSnap(self._doc_id, self._store.get(self._doc_id))

    async def delete(self) -> None:
        self._store.pop(self._doc_id, None)


class _FakeQuery:
    def __init__(
        self,
        store: dict[str, dict[str, Any]],
        filters: list[tuple[str, str, Any]] | None = None,
    ) -> None:
        self._store = store
        self._filters = filters or []

    def where(self, *, filter: Any) -> _FakeQuery:  # noqa: A002
        return _FakeQuery(
            self._store,
            [*self._filters, (filter.field_path, filter.op_string, filter.value)],
        )

    def order_by(self, _field: str) -> _FakeQuery:
        return self

    async def stream(self) -> Any:
        rows: list[tuple[str, dict[str, Any]]] = []
        for doc_id, data in self._store.items():
            key = data.get("key", "")
            ok = True
            for _path, op, val in self._filters:
                if op == ">=" and not (key >= val) or op == "<" and not (key < val):
                    ok = False
            if ok:
                rows.append((doc_id, data))
        rows.sort(key=lambda pair: pair[1].get("key", ""))
        for doc_id, data in rows:
            yield _FakeSnap(doc_id, data)


class _FakeCollection(_FakeQuery):
    def document(self, doc_id: str) -> _FakeDocRef:
        return _FakeDocRef(self._store, doc_id)


class _FakeFirestoreClient:
    def __init__(self) -> None:
        self._collections: dict[str, dict[str, dict[str, Any]]] = {}

    def collection(self, name: str) -> _FakeCollection:
        store = self._collections.setdefault(name, {})
        return _FakeCollection(store)


async def test_firestore_storage_protocol_and_crud() -> None:
    storage = FirestoreStorage("strands_test", client=_FakeFirestoreClient())
    assert isinstance(storage, Storage)

    await storage.write("sessions/u1/a.json", b'{"turn": 1}')
    await storage.write("sessions/u1/b.json", b'{"turn": 2}')
    await storage.write("sessions/u2/a.json", b'{"turn": 1}')

    assert await storage.read("sessions/u1/a.json") == b'{"turn": 1}'
    assert await storage.read("sessions/u1/missing.json") is None
    assert await storage.list("sessions/u1/") == [
        "sessions/u1/a.json",
        "sessions/u1/b.json",
    ]

    await storage.delete("sessions/u1/a.json")
    assert await storage.read("sessions/u1/a.json") is None
    assert await storage.list("sessions/u1/") == ["sessions/u1/b.json"]


async def test_snapshot_session_restores_across_agent_instances() -> None:
    storage = FirestoreStorage("strands_sessions", client=_FakeFirestoreClient())

    agent1 = Agent(
        model=SequenceStubModel(steps=[{"text": "a1"}, {"text": "a2"}]),
        storage=storage,
        session_manager=create_session_manager("user-alpha:sess-1", storage),
        state={"tier": "prod", "turn": 1},
        callback_handler=None,
    )
    await agent1.invoke_async("Turn 1")
    agent1.state.set("turn", 2)
    await agent1.invoke_async("Turn 2")

    agent2 = Agent(
        model=SequenceStubModel(steps=[{"text": "a3"}]),
        storage=storage,
        session_manager=create_session_manager("user-alpha:sess-1", storage),
        callback_handler=None,
    )
    assert len(agent2.messages) == 4
    assert agent2.state.get("tier") == "prod"
    assert agent2.state.get("turn") == 2


def test_cloud_storage_factory_backends() -> None:
    assert isinstance(create_storage(Settings(storage_backend="memory")), InMemoryStorage)
    assert isinstance(
        create_storage(Settings(storage_backend="firestore", gcp_project="proj-1")),
        FirestoreStorage,
    )
    assert isinstance(
        create_storage(Settings(storage_backend="s3", s3_bucket="my-bucket")),
        S3Storage,
    )
    from strands_dynamodb_storage import DynamoDBStorage

    ddb = create_storage(
        Settings(storage_backend="dynamodb", dynamodb_table_name="my-table", aws_region="us-east-1")
    )
    assert isinstance(ddb, DynamoDBStorage)


async def test_vertex_rag_memory_store_retrieve_contexts() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = request.read().decode("utf-8")
        return httpx.Response(
            200,
            json={
                "contexts": {
                    "contexts": [
                        {
                            "text": "Scale Cloud Run workers with concurrency >= 40.",
                            "sourceUri": "gs://docs/scaling.md",
                            "score": 0.92,
                        }
                    ]
                }
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    store = VertexRagMemoryStore(
        rag_corpus="projects/demo-proj/locations/us-central1/ragCorpora/999",
        http_client=client,
        token_provider=lambda: "fake-token",
    )

    entries = await store.search("Cloud Run scaling", options=SearchOptions(max_search_results=3))
    await client.aclose()

    import json

    assert captured["url"] == (
        "https://us-central1-aiplatform.googleapis.com/v1/"
        "projects/demo-proj/locations/us-central1:retrieveContexts"
    )
    assert captured["auth"] == "Bearer fake-token"
    parsed_body = json.loads(captured["body"])
    assert parsed_body["query"]["rag_retrieval_config"]["top_k"] == 3
    assert len(entries) == 1
    assert entries[0].content.startswith("[gs://docs/scaling.md]")


def test_memory_manager_factory_modes(monkeypatch: Any) -> None:
    storage = InMemoryStorage()

    assert create_knowledge_memory_manager(Settings(memory_backend="none"), storage) is None
    assert create_user_memory_manager(Settings(user_memory_backend="none"), storage, "u1") is None

    # Storage-backed FileMemoryStore across tool / inject / hybrid
    mm_tool = create_knowledge_memory_manager(
        Settings(memory_backend="storage", rag_mode="tool"),
        storage,
    )
    assert mm_tool is not None and isinstance(mm_tool._stores[0], FileMemoryStore)
    assert mm_tool._search_tool_config is not False
    assert mm_tool._injection_config is False

    mm_inject = create_knowledge_memory_manager(
        Settings(memory_backend="storage", rag_mode="inject"),
        storage,
    )
    assert mm_inject is not None
    assert mm_inject._search_tool_config is False
    assert mm_inject._injection_config is not False

    # Vertex RAG MemoryStore
    mm_vertex = create_knowledge_memory_manager(
        Settings(
            memory_backend="vertex_rag",
            vertex_rag_corpus="projects/p1/locations/us-central1/ragCorpora/c1",
            rag_mode="hybrid",
        ),
        storage,
    )
    assert mm_vertex is not None and isinstance(mm_vertex._stores[0], VertexRagMemoryStore)

    # AWS Bedrock Knowledge Base Store (mock boto3 client so no AWS creds needed)
    monkeypatch.setattr("boto3.client", MagicMock())
    mm_bedrock = create_knowledge_memory_manager(
        Settings(memory_backend="bedrock_kb", bedrock_kb_id="KB123"),
        storage,
    )
    assert mm_bedrock is not None and isinstance(mm_bedrock._stores[0], BedrockKnowledgeBaseStore)
