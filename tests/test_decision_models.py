"""Tests for GeminiDecisionModel, BeforeModel/AfterTools decision gates, and ClassifierStrategy."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from strands.decisions import (
    DecisionInput,
    DecisionMetadata,
    DecisionModel,
    DecisionResult,
    LLMDecisionModel,
    Question,
    Uncertain,
)
from strands.decisions.decisions_api_decision_model import DecisionsAPIDecisionModel
from strands.decisions.sagemaker_decision_model import SageMakerDecisionModel
from strands.decisions.typesafe_decision_model import TypeSafeDecisionModel
from strands.models.routing import ClassifierStrategy, ModelRouter
from strands.types.content import Messages
from strands.types.event_loop import Usage
from strands.types.exceptions import ModelThrottledException
from strands.types.tools import ToolSpec

from multi_agent_setup.agents.orchestrator import AgentSystemFactory
from multi_agent_setup.config import Settings
from multi_agent_setup.decisions.factory import create_decision_model
from multi_agent_setup.decisions.gemini_decision import GeminiDecisionModel
from multi_agent_setup.models.factory import ModelProviderFactory
from tests.conftest import StubModelFactory, latest_turn_prompt_and_results


class _FakeDecisionModel(DecisionModel):
    """Deterministic in-memory DecisionModel stub for verifying loop gate behavior."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[tuple[DecisionInput, dict[str, Question]]] = []

    async def _ask(
        self,
        state: DecisionInput,
        questions: dict[str, Question],
        **kwargs: Any,
    ) -> DecisionResult:
        self.calls.append((state, questions))
        answers = self._handler(state, questions)
        return DecisionResult(
            answers=answers,
            metadata=DecisionMetadata(
                latency_ms=2,
                provider_name="stub-decision",
                model_id="stub-decision-1",
                confidence={k: 0.95 for k in answers},
            ),
            usage=Usage(inputTokens=15, outputTokens=0, totalTokens=15),
        )


async def test_gemini_decision_model_noul_choice_uncertain_and_throttling() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read().decode("utf-8"))
        captured.append(
            {
                "url": str(request.url),
                "key": request.headers.get("x-goog-api-key"),
                "body": body,
            }
        )
        if "THROTTLE" in body["input"]:
            return httpx.Response(429, json={"error": {"message": "rate limited"}})
        return httpx.Response(
            200,
            json={
                "answers": {
                    "proceed": {"type": "noul", "noul": 0.91, "confidence": 0.91},
                    "route": {
                        "type": "choice",
                        "choice": "task_agent",
                        "probabilities": {"retrieval_agent": 0.12, "task_agent": 0.88},
                        "confidence": 0.88,
                    },
                    "uncertain_check": {"type": "noul", "noul": 0.55, "confidence": 0.55},
                },
                "usage": {"total_input_tokens": 120, "total_output_tokens": 0},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    model = GeminiDecisionModel(
        api_key="test-gemini-key",
        default_min_confidence=0.7,
        http_client=client,
    )

    messages: Messages = [
        {"role": "user", "content": [{"text": "Run task"}]},
        {
            "role": "assistant",
            "content": [
                {"toolUse": {"name": "task_agent", "toolUseId": "t1", "input": {"query": "x"}}}
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "t1",
                        "status": "success",
                        "content": [{"text": "ok"}],
                    }
                }
            ],
        },
    ]

    result = await model.ask(
        messages,
        {
            "proceed": {"question": "Proceed with model call?", "choices": "boolean"},
            "route": {"question": "Which agent?", "choices": ["retrieval_agent", "task_agent"]},
            "uncertain_check": {
                "question": "High confidence?",
                "choices": "boolean",
                "uncertainty": {"min_confidence": 0.8},
            },
        },
    )

    assert captured[0]["url"] == "https://generativelanguage.googleapis.com/v1beta/decisions"
    assert captured[0]["key"] == "test-gemini-key"
    assert "[toolResult status=success] ok" in captured[0]["body"]["input"]
    assert captured[0]["body"]["questions"]["proceed"]["type"] == "noul"
    assert captured[0]["body"]["questions"]["route"]["type"] == "choice"

    assert result.answers["proceed"] is True
    assert result.answers["route"] == "task_agent"
    assert isinstance(result.answers["uncertain_check"], Uncertain)
    assert result.usage == {"inputTokens": 120, "outputTokens": 0, "totalTokens": 120}

    with pytest.raises(ModelThrottledException):
        await model.ask("THROTTLE", {"proceed": {"question": "Proceed?", "choices": "boolean"}})
    await client.aclose()


async def test_before_model_decision_gate_blocks_and_allows() -> None:
    model_calls = 0

    def orch_responder(messages: Messages, _specs: list[ToolSpec], _sys: str) -> dict[str, Any]:
        nonlocal model_calls
        model_calls += 1
        return {"text": "generative-model-ran"}

    def gate_handler(state: DecisionInput, questions: dict[str, Question]) -> dict[str, Any]:
        serialized = json.dumps(state, default=str)
        return {"proceed": "BLOCK" not in serialized}

    decider = _FakeDecisionModel(gate_handler)
    settings = Settings(
        model_provider="bedrock",
        storage_backend="memory",
        enable_before_model_decision=True,
        enable_after_tools_decision=False,
    )
    factory = AgentSystemFactory(
        settings,
        model_factory=StubModelFactory(settings, orchestrator_responder=orch_responder),
        decision_model=decider,
    )

    # Blocked before InvokeModelStage -> 0 generative model calls
    blocked = await factory.invoke("BLOCK this prompt", user_id="u-1", session_id="s-block")
    assert model_calls == 0
    assert blocked.stop_reason == "end_turn"
    assert "cancelled" in blocked.answer.lower()
    assert (
        blocked.working_memory["decision:main_orchestrator:before_model"]["value"]["answers"]
        == {"proceed": False}
    )
    assert any(
        e.layer == "decision" and e.event_name == "BeforeModelDecision"
        for e in blocked.loop_trace
    )

    # Allowed -> generative model runs once
    allowed = await factory.invoke("ALLOW this prompt", user_id="u-1", session_id="s-allow")
    assert model_calls == 1
    assert allowed.answer == "generative-model-ran"


async def test_after_tools_decision_gate_can_end_turn_early() -> None:
    model_calls = 0

    def orch_responder(messages: Messages, _specs: list[ToolSpec], _sys: str) -> dict[str, Any]:
        nonlocal model_calls
        model_calls += 1
        prompt, results = latest_turn_prompt_and_results(messages)
        if "task_agent" not in results:
            return {"tool_calls": [{"name": "task_agent", "input": {"query": prompt}}]}
        return {"text": f"synthesized:{results['task_agent'][0]}"}

    def spec_responder(_messages: Messages, _specs: list[ToolSpec], _sys: str) -> dict[str, Any]:
        return {"text": "direct-tool-answer"}

    def after_tools_handler(state: DecisionInput, _q: dict[str, Question]) -> dict[str, Any]:
        serialized = json.dumps(state, default=str)
        # Skip second orchestrator model call when input asks to STOP_AFTER_TOOLS
        return {"continue_loop": "STOP_AFTER_TOOLS" not in serialized}

    decider = _FakeDecisionModel(after_tools_handler)
    settings = Settings(
        model_provider="bedrock",
        storage_backend="memory",
        enable_before_model_decision=False,
        enable_after_tools_decision=True,
    )
    factory = AgentSystemFactory(
        settings,
        model_factory=StubModelFactory(
            settings,
            orchestrator_responder=orch_responder,
            specialist_responder=spec_responder,
        ),
        decision_model=decider,
    )

    # Case 1: Decision model stops loop immediately after tool execution -> only 1 main model call
    early = await factory.invoke("STOP_AFTER_TOOLS", user_id="u-1", session_id="s-early")
    assert model_calls == 1
    assert early.stop_reason == "end_turn"
    assert early.answer == "direct-tool-answer"
    assert any(
        e.layer == "decision" and e.event_name == "AfterToolsDecision"
        for e in early.loop_trace
    )

    # Case 2: Decision model continues loop -> 2nd main model call synthesizes response
    model_calls = 0
    cont = await factory.invoke("RUN_SYNTHESIS", user_id="u-1", session_id="s-cont")
    assert model_calls == 2
    assert cont.answer == "synthesized:direct-tool-answer"


def test_decision_model_factory_and_classifier_router(monkeypatch: Any) -> None:
    mf = ModelProviderFactory(Settings(model_provider="bedrock"))
    assert create_decision_model(Settings(decision_provider="none"), mf) is None

    gem = create_decision_model(
        Settings(decision_provider="gemini_decision", gemini_api_key="k1"),
        mf,
    )
    assert isinstance(gem, GeminiDecisionModel)

    llm_dec = create_decision_model(
        Settings(decision_provider="llm", model_provider="bedrock"),
        mf,
    )
    assert isinstance(llm_dec, LLMDecisionModel)

    dapi = create_decision_model(
        Settings(decision_provider="decisions_api", decisions_api_key="k2"),
        mf,
    )
    assert isinstance(dapi, DecisionsAPIDecisionModel)

    ts = create_decision_model(
        Settings(decision_provider="typesafe", typesafe_api_key="k3"),
        mf,
    )
    assert isinstance(ts, TypeSafeDecisionModel)

    monkeypatch.setattr("boto3.client", MagicMock())
    sm = create_decision_model(
        Settings(decision_provider="sagemaker", decision_model_id="my-sagemaker-ep"),
        mf,
    )
    assert isinstance(sm, SageMakerDecisionModel)

    # Wire ClassifierStrategy when fallback_model_id and routing_strategy='decision' are set
    routed_settings = Settings(
        model_provider="bedrock",
        fallback_model_id="us.amazon.nova-pro-v1:0",
        model_routing_strategy="decision",
    )
    router = ModelProviderFactory(routed_settings).build(decision_model=gem)
    assert isinstance(router, ModelRouter)
    assert isinstance(router._strategy, ClassifierStrategy)
