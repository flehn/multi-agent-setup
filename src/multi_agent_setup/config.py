"""Application configuration loaded from environment variables (MAS_*)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the Strands multi-agent system."""

    model_config = SettingsConfigDict(
        env_prefix="MAS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Model provider & routing
    model_provider: Literal["scripted", "bedrock", "vertex", "gemini"] = "scripted"
    orchestrator_model_id: str = "scripted-orchestrator-v1"
    subagent_model_id: str = "scripted-specialist-v1"
    fallback_model_id: str | None = None

    # Cloud provider settings
    aws_region: str = "us-east-1"
    gcp_project: str | None = None
    gcp_location: str = "us-central1"
    gemini_api_key: str | None = None

    # Storage & Databases
    storage_backend: Literal["memory", "file", "sqlite", "s3"] = "sqlite"
    storage_path: str = "./.data/mas_storage.db"
    s3_bucket: str | None = None
    s3_prefix: str = "multi-agent-setup/"
    domain_db_path: str = "./.data/domain_ops.db"

    # RAG & Memory
    rag_mode: Literal["tool", "inject", "hybrid"] = "hybrid"
    rag_top_k: int = Field(default=3, ge=1, le=20)

    # Subagents & MCP
    enabled_subagents: list[str] = Field(
        default_factory=lambda: ["knowledge_specialist", "operations_specialist"]
    )
    enable_strands_mcp_tool: bool = False

    # Agent Loop safety boundaries
    orchestrator_max_turns: int = Field(default=6, ge=1, le=50)
    subagent_max_turns: int = Field(default=4, ge=1, le=50)
    max_total_tokens: int = Field(default=16000, ge=256)
    max_tool_calls_per_invocation: int = Field(default=8, ge=1, le=100)
    request_timeout_seconds: float = Field(default=30.0, gt=0.1)

    # Local scripted testing / latency simulation
    scripted_latency_ms: float = Field(default=0.0, ge=0.0)
