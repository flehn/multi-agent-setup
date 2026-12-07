"""Default built-in specialist subagents and default registry builder."""

from __future__ import annotations

from collections.abc import Sequence

from multi_agent_setup.agents.registry import SubagentRegistry
from multi_agent_setup.agents.specialists.knowledge_specialist import (
    build_knowledge_specialist_spec,
)
from multi_agent_setup.agents.specialists.operations_specialist import (
    build_operations_specialist_spec,
)


def create_default_registry(enabled_names: Sequence[str] | None = None) -> SubagentRegistry:
    """Create a SubagentRegistry populated with the configured built-in specialists."""
    registry = SubagentRegistry()
    builtins = [
        build_knowledge_specialist_spec(),
        build_operations_specialist_spec(),
    ]
    enabled_set = set(enabled_names) if enabled_names is not None else None
    for spec in builtins:
        if enabled_set is None or spec.name in enabled_set:
            registry.register(spec)
    return registry
