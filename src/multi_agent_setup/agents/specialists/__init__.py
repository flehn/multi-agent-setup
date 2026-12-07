"""Default specialist subagents and registry builder."""

from __future__ import annotations

from collections.abc import Sequence

from multi_agent_setup.agents.registry import SubagentRegistry
from multi_agent_setup.agents.specialists.retrieval_agent import build_retrieval_agent_spec
from multi_agent_setup.agents.specialists.task_agent import build_task_agent_spec


def create_default_registry(enabled_names: Sequence[str] | None = None) -> SubagentRegistry:
    """Create a SubagentRegistry populated with the configured template specialists."""
    registry = SubagentRegistry()
    builtins = [
        build_retrieval_agent_spec(),
        build_task_agent_spec(),
    ]
    enabled_set = set(enabled_names) if enabled_names is not None else None
    for spec in builtins:
        if enabled_set is None or spec.name in enabled_set:
            registry.register(spec)
    return registry
