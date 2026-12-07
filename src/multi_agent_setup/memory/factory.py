"""Strands MemoryManager factories for Bedrock KB, Vertex RAG, DynamoDB, and Storage."""

from __future__ import annotations

from typing import Any, Literal, cast

from strands.memory import MemoryInjectionConfig, MemoryManager, MemoryStore, MemoryToolConfig
from strands.storage import Storage
from strands.vended_memory_stores.bedrock_knowledge_base import BedrockKnowledgeBaseStore
from strands.vended_memory_stores.file_memory_store import FileMemoryStore

from multi_agent_setup.config import Settings
from multi_agent_setup.memory.vertex_rag import VertexRagMemoryStore


def _wrap_stores(
    stores: list[MemoryStore],
    *,
    rag_mode: Literal["tool", "inject", "hybrid"],
    top_k: int,
    writable: bool = False,
) -> MemoryManager:
    enable_tool = rag_mode in ("tool", "hybrid")
    enable_inject = rag_mode in ("inject", "hybrid")

    search_cfg: MemoryToolConfig | bool = (
        MemoryToolConfig(
            name="search_memory",
            description="Search knowledge base and persistent memory stores.",
        )
        if enable_tool
        else False
    )
    injection_cfg: MemoryInjectionConfig | bool = (
        MemoryInjectionConfig(max_entries=top_k) if enable_inject else False
    )
    return MemoryManager(
        stores=stores,
        search_tool_config=search_cfg,
        add_tool_config=writable,
        injection=injection_cfg,
    )


def _create_dynamodb_memory_store(
    *,
    settings: Settings,
    storage: Storage[Any, Any],
    name: str,
    writable: bool,
) -> MemoryStore:
    try:
        from strands_dynamodb_storage import BedrockEmbedder, DynamoDBMemoryStore, DynamoDBStorage
    except ImportError as exc:
        raise ImportError(
            "strands-dynamodb-storage is required when memory_backend='dynamodb'. "
            "Install with `uv sync --extra aws` or `pip install 'multi-agent-setup[aws]'`."
        ) from exc

    if isinstance(storage, DynamoDBStorage):
        ddb_storage = storage
    else:
        if not settings.dynamodb_table_name:
            raise ValueError("MAS_DYNAMODB_TABLE_NAME is required for DynamoDB memory store.")
        ddb_storage = DynamoDBStorage(settings.dynamodb_table_name, region_name=settings.aws_region)

    return cast(
        MemoryStore,
        DynamoDBMemoryStore(
            storage=ddb_storage,
            embedder=BedrockEmbedder(region_name=settings.aws_region),
            name=name,
            max_search_results=settings.rag_top_k,
            writable=writable,
        ),
    )


def create_knowledge_memory_manager(
    settings: Settings,
    storage: Storage[Any, Any],
) -> MemoryManager | None:
    """Build the MemoryManager for the retrieval specialist based on MAS_MEMORY_BACKEND."""
    backend = settings.memory_backend
    if backend == "none":
        return None

    store: MemoryStore
    if backend == "bedrock_kb":
        if not settings.bedrock_kb_id:
            raise ValueError("MAS_BEDROCK_KB_ID is required when MAS_MEMORY_BACKEND=bedrock_kb.")
        store = BedrockKnowledgeBaseStore(
            name="knowledge_base",
            description="Amazon Bedrock Knowledge Base retrieval store.",
            max_search_results=settings.rag_top_k,
            config={
                "knowledge_base_id": settings.bedrock_kb_id,
                "region_name": settings.aws_region,
            },
        )
    elif backend == "vertex_rag":
        if not settings.vertex_rag_corpus:
            raise ValueError(
                "MAS_VERTEX_RAG_CORPUS is required when MAS_MEMORY_BACKEND=vertex_rag."
            )
        store = VertexRagMemoryStore(
            rag_corpus=settings.vertex_rag_corpus,
            project=settings.gcp_project,
            location=settings.gcp_location,
            max_search_results=settings.rag_top_k,
        )
    elif backend == "dynamodb":
        store = _create_dynamodb_memory_store(
            settings=settings,
            storage=storage,
            name="knowledge_base",
            writable=False,
        )
    elif backend == "storage":
        store = FileMemoryStore(
            name="knowledge_base",
            description="Knowledge store backed by Strands Storage.",
            storage=storage,
            max_search_results=settings.rag_top_k,
            writable=True,
        )
    else:
        raise ValueError(f"Unsupported memory_backend: {backend}")

    return _wrap_stores([store], rag_mode=settings.rag_mode, top_k=settings.rag_top_k)


def create_user_memory_manager(
    settings: Settings,
    storage: Storage[Any, Any],
    user_id: str,
) -> MemoryManager | None:
    """Build optional per-user cross-session MemoryManager for the orchestrator."""
    backend = settings.user_memory_backend
    if backend == "none":
        return None

    store_name = f"user_{user_id}"
    if backend == "dynamodb":
        store = _create_dynamodb_memory_store(
            settings=settings,
            storage=storage,
            name=store_name,
            writable=True,
        )
    elif backend == "storage":
        store = FileMemoryStore(
            name=store_name,
            description=f"Cross-session memory for user {user_id}.",
            storage=storage,
            max_search_results=settings.rag_top_k,
            writable=True,
        )
    else:
        raise ValueError(f"Unsupported user_memory_backend: {backend}")

    return _wrap_stores(
        [store],
        rag_mode="hybrid",
        top_k=settings.rag_top_k,
        writable=True,
    )
