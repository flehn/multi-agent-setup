"""Strands Plugin integrating DecisionModels before model calls and after tool execution."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from strands.decisions import DecisionModel, DecisionResult, Question, Uncertain
from strands.hooks import AfterToolsEvent, BeforeModelCallEvent
from strands.plugins import Plugin, hook
from strands.types.content import ContentBlock, Message

from multi_agent_setup.loop.working_memory import (
    SharedWorkingMemory,
    get_or_create_working_memory,
)

BeforeModelPolicy = Callable[[DecisionResult, BeforeModelCallEvent], bool | str | None]
AfterToolsPolicy = Callable[
    [DecisionResult, AfterToolsEvent],
    bool | str | list[ContentBlock] | None,
]


def _serialize_decision_answers(result: DecisionResult) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in result.answers.items():
        if isinstance(val, Uncertain):
            out[key] = {"uncertain": True, "reason": val.reason}
        else:
            out[key] = val
    return out


def _extract_tool_results_text(message: Message) -> str:
    chunks: list[str] = []
    for block in message.get("content", []):
        if not isinstance(block, dict) or "toolResult" not in block:
            continue
        for item in block["toolResult"].get("content", []):
            if isinstance(item, dict) and "text" in item and isinstance(item["text"], str):
                chunks.append(item["text"])
    return "\n".join(chunks).strip()


class DecisionLoopPlugin(Plugin):
    """Evaluates a Strands DecisionModel before InvokeModelStage and/or after ExecuteToolStage."""

    name = "mas:decision-loop"

    def __init__(
        self,
        decision_model: DecisionModel,
        *,
        agent_name: str = "agent",
        enable_before_model: bool = True,
        before_model_trigger: Literal["every_turn", "user_turn"] = "every_turn",
        before_model_questions: dict[str, Question] | None = None,
        before_model_question_text: str = (
            "Should the agent proceed with calling the generative model for this request?"
        ),
        before_model_policy: BeforeModelPolicy | None = None,
        enable_after_tools: bool = True,
        after_tools_questions: dict[str, Question] | None = None,
        after_tools_question_text: str = (
            "Do the tool results require another generative model call rather than ending now?"
        ),
        after_tools_policy: AfterToolsPolicy | None = None,
        min_confidence: float = 0.5,
        block_on_uncertain: bool = False,
        default_working_memory: SharedWorkingMemory | None = None,
    ) -> None:
        self.decision_model = decision_model
        self.agent_name = agent_name
        self.enable_before_model = enable_before_model
        self.before_model_trigger = before_model_trigger
        self.before_model_questions: dict[str, Question] = before_model_questions or {
            "proceed": {
                "question": before_model_question_text,
                "choices": "boolean",
                "uncertainty": {"min_confidence": min_confidence},
            }
        }
        self.before_model_policy = before_model_policy

        self.enable_after_tools = enable_after_tools
        self.after_tools_questions: dict[str, Question] = after_tools_questions or {
            "continue_loop": {
                "question": after_tools_question_text,
                "choices": "boolean",
                "uncertainty": {"min_confidence": min_confidence},
            }
        }
        self.after_tools_policy = after_tools_policy
        self.block_on_uncertain = block_on_uncertain
        self._default_wm = default_working_memory
        super().__init__()

    def _resolve_wm(self, invocation_state: dict[str, Any] | None) -> SharedWorkingMemory | None:
        if invocation_state is not None:
            wm = get_or_create_working_memory(invocation_state)
            self._default_wm = wm
            return wm
        return self._default_wm

    def _record_decision(
        self,
        wm: SharedWorkingMemory | None,
        *,
        stage_key: str,
        event_name: str,
        result: DecisionResult,
    ) -> None:
        if wm is None:
            return
        payload = {
            "answers": _serialize_decision_answers(result),
            "confidence": result.metadata.confidence,
            "probabilities": result.metadata.probabilities,
            "latency_ms": result.metadata.latency_ms,
            "model_id": result.metadata.model_id,
        }
        wm.put(f"decision:{self.agent_name}:{stage_key}", payload, author=self.agent_name)
        wm.record_trace(
            self.agent_name,
            "decision",
            event_name,
            answers=payload["answers"],
            confidence=payload["confidence"],
            latency_ms=payload["latency_ms"],
        )

    @hook
    async def on_before_model_call(self, event: BeforeModelCallEvent) -> None:
        """Evaluate DecisionModel before calling the generative model."""
        if not self.enable_before_model or not event.agent.messages:
            return

        if self.before_model_trigger == "user_turn":
            last_msg = event.agent.messages[-1]
            if any(
                isinstance(b, dict) and "toolResult" in b
                for b in last_msg.get("content", [])
            ):
                return

        result = await self.decision_model.ask(
            list(event.agent.messages),
            self.before_model_questions,
            invocation_context=event.invocation_context,
        )
        wm = self._resolve_wm(event.invocation_state)
        self._record_decision(
            wm,
            stage_key="before_model",
            event_name="BeforeModelDecision",
            result=result,
        )

        if self.before_model_policy is not None:
            decision = self.before_model_policy(result, event)
            if decision:
                event.cancel = decision
            return

        proceed = result.answers.get("proceed")
        if proceed is False:
            event.cancel = "Model invocation cancelled by pre-model decision gate."
        elif isinstance(proceed, Uncertain) and self.block_on_uncertain:
            reason = proceed.reason or "uncertain decision"
            event.cancel = f"Model invocation cancelled by pre-model decision gate ({reason})."

    @hook
    async def on_after_tools(self, event: AfterToolsEvent) -> None:
        """Evaluate DecisionModel after tool execution to decide whether to continue the loop."""
        if not self.enable_after_tools:
            return

        state = [*event.agent.messages, event.message]
        result = await self.decision_model.ask(
            state,
            self.after_tools_questions,
            invocation_context=event.invocation_context,
        )
        wm = self._resolve_wm(event.invocation_state)
        self._record_decision(
            wm,
            stage_key="after_tools",
            event_name="AfterToolsDecision",
            result=result,
        )

        if self.after_tools_policy is not None:
            end_turn = self.after_tools_policy(result, event)
            if end_turn:
                event.end_turn = end_turn
            return

        should_continue = result.answers.get("continue_loop")
        if should_continue is False or (
            isinstance(should_continue, Uncertain) and self.block_on_uncertain
        ):
            event.end_turn = _extract_tool_results_text(event.message) or True
