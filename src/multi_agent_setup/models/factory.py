"""Cloud-agnostic model factory supporting AWS Bedrock, GCP Vertex AI, Gemini, and ModelRouter."""

from __future__ import annotations

import os
from typing import Literal

from strands.decisions import DecisionModel
from strands.models import BedrockModel, Model
from strands.models.gemini import GeminiModel
from strands.models.routing import (
    ClassifierStrategy,
    FallbackStrategy,
    ModelRouter,
    RoutingCandidate,
    RoutingStrategy,
)

from multi_agent_setup.config import Settings


class ModelProviderFactory:
    """Builds stateless Strands Model (or ModelRouter) instances per cloud provider."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def build_by_id(self, model_id: str, *, temperature: float = 0.0) -> Model:
        """Build a single stateless Model instance for an explicit model_id."""
        provider = self.settings.model_provider

        if provider == "bedrock":
            return BedrockModel(
                model_id=model_id,
                region_name=self.settings.aws_region,
                temperature=temperature,
            )

        if provider == "vertex":
            project = self.settings.gcp_project or os.getenv("GOOGLE_CLOUD_PROJECT")
            if not project:
                raise ValueError(
                    "MAS_GCP_PROJECT (or GOOGLE_CLOUD_PROJECT) is required "
                    "when MAS_MODEL_PROVIDER=vertex."
                )
            return GeminiModel(
                client_args={
                    "vertexai": True,
                    "project": project,
                    "location": self.settings.gcp_location,
                },
                model_id=model_id,
                params={"temperature": temperature},
            )

        if provider == "gemini":
            api_key = self.settings.gemini_api_key or os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError(
                    "MAS_GEMINI_API_KEY (or GEMINI_API_KEY) is required "
                    "when MAS_MODEL_PROVIDER=gemini."
                )
            return GeminiModel(
                client_args={"api_key": api_key},
                model_id=model_id,
                params={"temperature": temperature},
            )

        raise ValueError(f"Unsupported model_provider: {provider}")

    def build(
        self,
        role: Literal["orchestrator", "specialist"] = "orchestrator",
        *,
        decision_model: DecisionModel | None = None,
    ) -> Model | ModelRouter:
        """Create the configured Model or ModelRouter for the requested agent role."""
        model_id = (
            self.settings.orchestrator_model_id
            if role == "orchestrator"
            else self.settings.subagent_model_id
        )
        temperature = 0.2 if role == "orchestrator" else 0.1
        primary = self.build_by_id(model_id, temperature=temperature)

        if self.settings.fallback_model_id:
            fallback = self.build_by_id(self.settings.fallback_model_id, temperature=temperature)
            strategy: RoutingStrategy = (
                ClassifierStrategy(decision_model)
                if self.settings.model_routing_strategy == "decision" and decision_model is not None
                else FallbackStrategy()
            )
            return ModelRouter(
                models=[
                    RoutingCandidate(
                        model=primary,
                        name="primary",
                        description=f"Primary {self.settings.model_provider} model ({model_id})",
                    ),
                    RoutingCandidate(
                        model=fallback,
                        name="fallback",
                        description=f"Fallback model ({self.settings.fallback_model_id})",
                    ),
                ],
                strategy=strategy,
            )
        return primary
