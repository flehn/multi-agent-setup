"""Multi-agent orchestration, extensible SubagentRegistry, and specialist agents."""

from multi_agent_setup.agents.orchestrator import AgentSystemFactory, InvocationOutput
from multi_agent_setup.agents.registry import (
    SubagentBuildContext,
    SubagentRegistry,
    SubagentSpec,
)
from multi_agent_setup.agents.specialists import create_default_registry

__all__ = [
    "AgentSystemFactory",
    "InvocationOutput",
    "SubagentBuildContext",
    "SubagentRegistry",
    "SubagentSpec",
    "create_default_registry",
]
