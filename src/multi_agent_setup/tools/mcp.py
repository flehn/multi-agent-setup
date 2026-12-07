"""Generic helpers for attaching external HTTP or stdio MCP servers to Strands agents."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from mcp import StdioServerParameters, stdio_client
from strands.tools.mcp import MCPClient


def create_http_mcp_client(
    url: str,
    *,
    headers: dict[str, str] | None = None,
) -> MCPClient:
    """Create a managed Strands MCPClient connected to a remote Streamable HTTP MCP server."""
    return MCPClient(url=url, headers=headers)


def create_stdio_mcp_client(
    command: str,
    *,
    args: Sequence[str] | None = None,
    env: dict[str, str] | None = None,
) -> MCPClient:
    """Create a managed Strands MCPClient connected to a local stdio MCP server process."""
    params = StdioServerParameters(
        command=command,
        args=list(args or ()),
        env=env,
    )
    return MCPClient(cast(Any, lambda: stdio_client(params)))
