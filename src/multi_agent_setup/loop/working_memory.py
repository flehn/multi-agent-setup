"""Thread-safe shared in-session working memory and agent loop trace board."""

from __future__ import annotations

import copy
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from strands import ToolContext, tool

WORKING_MEMORY_STATE_KEY = "working_memory"


@dataclass(slots=True)
class TraceEntry:
    """Single chronological event captured across hooks, middleware, or tools."""

    timestamp_ms: float
    agent_name: str
    layer: Literal["hook", "middleware", "tool"]
    event_name: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize entry into a JSON-friendly dictionary."""
        return {
            "timestamp_ms": round(self.timestamp_ms, 3),
            "agent_name": self.agent_name,
            "layer": self.layer,
            "event_name": self.event_name,
            "details": self.details,
        }


class SharedWorkingMemory:
    """Ephemeral, request-scoped scratchpad shared between the Main Agent and Subagents.

    Lives in Strands ``invocation_state["working_memory"]`` so all agents participating in a
    single request can exchange structured intermediate artifacts without bloating LLM prompts.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {}
        self._authors: dict[str, str] = {}
        self._trace: list[TraceEntry] = []
        self._start_perf = time.perf_counter()

    def put(self, key: str, value: Any, *, author: str = "unknown") -> None:
        """Store or overwrite an entry in shared working memory."""
        with self._lock:
            self._data[key] = copy.deepcopy(value)
            self._authors[key] = author

    def get(self, key: str, default: Any = None) -> Any:
        """Read a single entry from shared working memory."""
        with self._lock:
            if key not in self._data:
                return default
            return copy.deepcopy(self._data[key])

    def snapshot(self) -> dict[str, Any]:
        """Return a deep-copied snapshot of all stored working-memory entries."""
        with self._lock:
            return {
                k: {"value": copy.deepcopy(v), "author": self._authors.get(k, "unknown")}
                for k, v in self._data.items()
            }

    def values_dict(self) -> dict[str, Any]:
        """Return a shallow key -> value dictionary of stored data."""
        with self._lock:
            return {k: copy.deepcopy(v) for k, v in self._data.items()}

    def record_trace(
        self,
        agent_name: str,
        layer: Literal["hook", "middleware", "tool"],
        event_name: str,
        **details: Any,
    ) -> None:
        """Append a chronological lifecycle event to the invocation trace."""
        elapsed_ms = (time.perf_counter() - self._start_perf) * 1000.0
        entry = TraceEntry(
            timestamp_ms=elapsed_ms,
            agent_name=agent_name,
            layer=layer,
            event_name=event_name,
            details=details,
        )
        with self._lock:
            self._trace.append(entry)

    def get_trace(self) -> list[TraceEntry]:
        """Return a copy of all recorded trace events."""
        with self._lock:
            return list(self._trace)


def get_or_create_working_memory(invocation_state: dict[str, Any] | None) -> SharedWorkingMemory:
    """Return the SharedWorkingMemory bound to invocation_state, creating one if absent."""
    if invocation_state is None:
        return SharedWorkingMemory()
    existing = invocation_state.get(WORKING_MEMORY_STATE_KEY)
    if isinstance(existing, SharedWorkingMemory):
        return existing
    wm = SharedWorkingMemory()
    invocation_state[WORKING_MEMORY_STATE_KEY] = wm
    return wm


@tool(context=True)
def write_working_memory(
    tool_context: ToolContext,
    key: str,
    value: str,
    author: str = "agent",
) -> str:
    """Write a structured note or intermediate artifact to Shared In-Session Working Memory.

    Args:
        key: Logical identifier for the shared artifact (e.g., "tenant_metrics").
        value: JSON string or plain text payload to share with other agents in this invocation.
        author: Name of the agent writing this entry.

    Returns:
        Confirmation JSON string.
    """
    wm = get_or_create_working_memory(tool_context.invocation_state)
    parsed: Any
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        parsed = value
    wm.put(key, parsed, author=author)
    wm.record_trace(author, "tool", "write_working_memory", key=key)
    return json.dumps({"status": "stored", "key": key, "author": author})


@tool(context=True)
def read_working_memory(tool_context: ToolContext, key: str | None = None) -> str:
    """Read entries from Shared In-Session Working Memory written by other agents in this request.

    Args:
        key: Specific key to read. Omit to retrieve all shared working-memory entries.

    Returns:
        JSON string containing the requested entry or full working-memory board.
    """
    wm = get_or_create_working_memory(tool_context.invocation_state)
    wm.record_trace("agent", "tool", "read_working_memory", key=key or "*")
    if key:
        val = wm.get(key)
        return json.dumps({"key": key, "found": val is not None, "value": val}, default=str)
    return json.dumps({"entries": wm.snapshot()}, default=str)
