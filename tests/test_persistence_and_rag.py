"""Tests for Strands Storage, SnapshotSessionManager, RAG modes, and UserMemoryStore."""

from __future__ import annotations

from pathlib import Path

from strands import Agent
from strands.memory.types import SearchOptions
from strands.storage import Storage

from multi_agent_setup.agents.orchestrator import AgentSystemFactory
from multi_agent_setup.config import Settings
from multi_agent_setup.models.scripted import ScriptedLoopModel
from multi_agent_setup.persistence.factory import create_session_manager
from multi_agent_setup.persistence.sqlite_storage import SqliteDocumentStorage
from multi_agent_setup.rag.store import ScopedUserMemoryStore, VectorKnowledgeStore


async def test_sqlite_storage_protocol_and_crud(tmp_path: Path) -> None:
    storage = SqliteDocumentStorage(tmp_path / "kv.db")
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


async def test_snapshot_session_restores_across_agent_instances(tmp_path: Path) -> None:
    storage = SqliteDocumentStorage(tmp_path / "sessions.db")

    agent1 = Agent(
        model=ScriptedLoopModel(),
        storage=storage,
        session_manager=create_session_manager("user-alpha:sess-1", storage),
        state={"tier": "enterprise", "visit_count": 1},
        callback_handler=None,
    )
    await agent1.invoke_async("Hello from turn 1")
    agent1.state.set("visit_count", 2)
    # Persist updated state cleanly
    await agent1.invoke_async("Hello from turn 2")

    # Construct brand-new Agent instance reading from the same SQLite storage
    agent2 = Agent(
        model=ScriptedLoopModel(),
        storage=storage,
        session_manager=create_session_manager("user-alpha:sess-1", storage),
        callback_handler=None,
    )
    assert len(agent2.messages) == 4
    assert agent2.state.get("tier") == "enterprise"
    assert agent2.state.get("visit_count") == 2


async def test_rag_modes_tool_vs_inject(tmp_path: Path) -> None:
    # Mode 1: Agentic RAG tool only
    tool_factory = AgentSystemFactory(
        Settings(
            model_provider="scripted",
            storage_backend="sqlite",
            storage_path=str(tmp_path / "s1.db"),
            domain_db_path=str(tmp_path / "d1.db"),
            rag_mode="tool",
        )
    )
    out_tool = await tool_factory.invoke(
        "Explain the AWS Bedrock AgentCore deployment architecture.",
        user_id="u-rag",
        session_id="s-tool",
    )
    assert "Retrieved via RAG Tool" in out_tool.answer
    assert "Retrieved via Pre-Model Context Injection" not in out_tool.answer

    # Mode 2: Pre-model ContextInjector only (no search_knowledge_base tool call)
    inject_factory = AgentSystemFactory(
        Settings(
            model_provider="scripted",
            storage_backend="sqlite",
            storage_path=str(tmp_path / "s2.db"),
            domain_db_path=str(tmp_path / "d2.db"),
            rag_mode="inject",
        )
    )
    out_inject = await inject_factory.invoke(
        "Explain the GCP Vertex AI and Cloud Run scaling guide.",
        user_id="u-rag",
        session_id="s-inject",
    )
    assert "Retrieved via Pre-Model Context Injection" in out_inject.answer
    assert "Retrieved via RAG Tool" not in out_inject.answer
    tool_calls = [
        e for e in out_inject.loop_trace if e.details.get("tool_name") == "search_knowledge_base"
    ]
    assert tool_calls == []


async def test_vector_store_and_user_memory_isolation(tmp_path: Path) -> None:
    store = VectorKnowledgeStore(seed=True)
    await store.add(
        "Custom runbook: throttle limit increases require SRE sign-off.",
        metadata={"title": "SRE Runbook", "source": "runbooks/sre.md"},
    )
    hits = await store.search(
        "SRE sign-off throttle limit",
        options=SearchOptions(max_search_results=2),
    )
    assert hits
    assert "SRE Runbook" in hits[0].content

    storage = SqliteDocumentStorage(tmp_path / "user_mem.db")
    alice_mem = ScopedUserMemoryStore("alice", storage)
    bob_mem = ScopedUserMemoryStore("bob", storage)

    await alice_mem.add("Alice prefers eu-west-1 region and concise tables.")
    await bob_mem.add("Bob prefers us-east-1 region and detailed logs.")

    alice_hits = await alice_mem.search("region")
    bob_hits = await bob_mem.search("region")
    assert len(alice_hits) == 1 and "Alice" in alice_hits[0].content
    assert len(bob_hits) == 1 and "Bob" in bob_hits[0].content
