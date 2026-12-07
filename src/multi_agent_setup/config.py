"""Application configuration loaded from environment variables (MAS_*)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the Strands multi-agent template."""

    model_config = SettingsConfigDict(
        env_prefix="MAS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Model provider & routing
    model_provider: Literal["bedrock", "vertex", "gemini"] = "bedrock"
    orchestrator_model_id: str = "us.anthropic.claude-sonnet-4-20250514-v1:0"
    subagent_model_id: str = "us.anthropic.claude-sonnet-4-20250514-v1:0"
    fallback_model_id: str | None = None
    model_routing_strategy: Literal["fallback", "decision"] = "fallback"

    # Decision Models (Pre-Model / Post-Tools loop gates & classifier routing)
    decision_provider: Literal[
        "none", "gemini_decision", "llm", "decisions_api", "typesafe", "sagemaker"
    ] = "none"
    decision_model_id: str | None = None
    decision_min_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    decisions_api_key: str | None = None
    typesafe_api_key: str | None = None
    enable_before_model_decision: bool = False
    before_model_decision_trigger: Literal["every_turn", "user_turn"] = "every_turn"
    before_model_decision_question: str = (
        "Should the agent proceed with calling the generative model for this conversation state?"
    )
    block_on_uncertain_decision: bool = False
    enable_after_tools_decision: bool = False
    after_tools_decision_question: str = (
        "Do the tool results require another generative model call rather than ending the turn now?"
    )
    apply_decisions_to_subagents: bool = False

    # Cloud provider settings
    aws_region: str = "us-east-1"
    gcp_project: str | None = None
    gcp_location: str = "us-central1"
    gemini_api_key: str | None = None

    # Storage backend (sessions & snapshots)
    storage_backend: Literal["memory", "dynamodb", "firestore", "s3"] = "memory"
    dynamodb_table_name: str | None = None
    firestore_collection: str = "strands_storage"
    firestore_database: str | None = None
    s3_bucket: str | None = None
    s3_prefix: str = "sessions/"

    # Memory & RAG backends
    memory_backend: Literal["none", "bedrock_kb", "vertex_rag", "dynamodb", "storage"] = "none"
    user_memory_backend: Literal["none", "dynamodb", "storage"] = "none"
    rag_mode: Literal["tool", "inject", "hybrid"] = "hybrid"
    rag_top_k: int = Field(default=5, ge=1, le=20)
    bedrock_kb_id: str | None = None
    vertex_rag_corpus: str | None = None

    # Subagents & external MCP servers
    enabled_subagents: list[str] = Field(
        default_factory=lambda: ["retrieval_agent", "task_agent"]
    )
    mcp_server_urls: list[str] = Field(default_factory=list)

    # Agent Loop safety boundaries
    orchestrator_max_turns: int = Field(default=8, ge=1, le=50)
    subagent_max_turns: int = Field(default=4, ge=1, le=50)
    max_total_tokens: int = Field(default=32000, ge=256)
    max_tool_calls_per_invocation: int = Field(default=12, ge=1, le=100)
    request_timeout_seconds: float = Field(default=60.0, gt=0.1)
