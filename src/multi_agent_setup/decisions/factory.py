"""Factories for creating Strands DecisionModels and DecisionLoopPlugin instances."""

from __future__ import annotations

from strands.decisions import DecisionModel, LLMDecisionModel
from strands.decisions.decisions_api_decision_model import DecisionsAPIDecisionModel
from strands.decisions.sagemaker_decision_model import SageMakerDecisionModel
from strands.decisions.typesafe_decision_model import TypeSafeDecisionModel

from multi_agent_setup.config import Settings
from multi_agent_setup.decisions.gemini_decision import GeminiDecisionModel
from multi_agent_setup.decisions.plugin import DecisionLoopPlugin
from multi_agent_setup.loop.working_memory import SharedWorkingMemory
from multi_agent_setup.models.factory import ModelProviderFactory


def create_decision_model(
    settings: Settings,
    model_factory: ModelProviderFactory,
) -> DecisionModel | None:
    """Build the configured DecisionModel backend, or None when disabled."""
    provider = settings.decision_provider
    if provider == "none":
        return None

    if provider == "gemini_decision":
        return GeminiDecisionModel(
            api_key=settings.gemini_api_key,
            model_id=settings.decision_model_id or "gemini-decision-1",
            default_min_confidence=settings.decision_min_confidence,
        )

    if provider == "llm":
        model_id = settings.decision_model_id or settings.subagent_model_id
        return LLMDecisionModel(model=model_factory.build_by_id(model_id, temperature=0.0))

    if provider == "decisions_api":
        return DecisionsAPIDecisionModel(
            api_key=settings.decisions_api_key,
            model_id=settings.decision_model_id or "~typesafe/jev-latest",
            default_min_confidence=settings.decision_min_confidence,
        )

    if provider == "typesafe":
        return TypeSafeDecisionModel(
            api_key=settings.typesafe_api_key,
            model_id=settings.decision_model_id or "jev-latest",
            default_min_confidence=settings.decision_min_confidence,
        )

    if provider == "sagemaker":
        if not settings.decision_model_id:
            raise ValueError(
                "MAS_DECISION_MODEL_ID (SageMaker endpoint name) is required "
                "when MAS_DECISION_PROVIDER=sagemaker."
            )
        return SageMakerDecisionModel(
            endpoint_name=settings.decision_model_id,
            region_name=settings.aws_region,
            default_min_confidence=settings.decision_min_confidence,
        )

    raise ValueError(f"Unsupported decision_provider: {provider}")


def create_decision_loop_plugin(
    settings: Settings,
    decision_model: DecisionModel | None,
    *,
    agent_name: str,
    working_memory: SharedWorkingMemory | None = None,
    enable_before_model: bool | None = None,
    enable_after_tools: bool | None = None,
) -> DecisionLoopPlugin | None:
    """Build DecisionLoopPlugin when a DecisionModel and at least one gate are active."""
    if decision_model is None:
        return None

    before_flag = (
        settings.enable_before_model_decision
        if enable_before_model is None
        else enable_before_model
    )
    after_flag = (
        settings.enable_after_tools_decision
        if enable_after_tools is None
        else enable_after_tools
    )
    if not before_flag and not after_flag:
        return None

    return DecisionLoopPlugin(
        decision_model,
        agent_name=agent_name,
        enable_before_model=before_flag,
        before_model_trigger=settings.before_model_decision_trigger,
        before_model_question_text=settings.before_model_decision_question,
        enable_after_tools=after_flag,
        after_tools_question_text=settings.after_tools_decision_question,
        min_confidence=settings.decision_min_confidence,
        block_on_uncertain=settings.block_on_uncertain_decision,
        default_working_memory=working_memory,
    )
