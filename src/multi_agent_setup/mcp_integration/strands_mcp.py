"""Strands MCPClient wiring for the official strands-agents-mcp-server."""

from __future__ import annotations

from typing import Any, cast

from mcp import StdioServerParameters, stdio_client
from strands.tools.mcp import MCPClient


def create_strands_docs_mcp_client() -> MCPClient:
    """Create a managed Strands MCPClient connected to strands-agents-mcp-server over stdio."""
    return MCPClient(
        cast(
            Any,
            lambda: stdio_client(
                StdioServerParameters(
                    command="uvx",
                    args=["strands-agents-mcp-server"],
                )
            ),
        )
    )
