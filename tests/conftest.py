"""Shared test fixtures providing a generic, domain-free stub Strands Model."""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Sequence
from typing import Any, Literal, TypeVar

from pydantic import BaseModel
from strands.decisions import DecisionModel
from strands.models.model import Model
from strands.models.routing import ModelRouter
from strands.types.content import Messages, SystemContentBlock
from strands.types.streaming import StreamEvent
from strands.types.tools import ToolChoice, ToolSpec

from multi_agent_setup.config import Settings
from multi_agent_setup.models.factory import ModelProviderFactory

T = TypeVar("T", bound=BaseModel)

StepResponder = Callable[[Messages, list[ToolSpec], str], dict[str, Any]]


class SequenceStubModel(Model):
    """Minimal domain-free test double emitting real Strands StreamEvents."""

    def __init__(
        self,
        *,
        steps: Sequence[dict[str, Any]] | None = None,
        responder: StepResponder | None = None,
        latency_ms: float = 0.0,
    ) -> None:
        self._steps = list(steps or [])
        self._responder = responder
        self._cursor = 0
        self._lock = threading.Lock()
        self._config: dict[str, Any] = {
            "model_id": "stub-test-model",
            "latency_ms": latency_ms,
            "context_window_limit": 128_000,
        }

    def get_config(self) -> dict[str, Any]:
        return dict(self._config)

    def update_config(self, **model_config: Any) -> None:
        self._config.update(model_config)

    async def structured_output(
        self,
        output_model: type[T],
        prompt: Messages,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[dict[str, T | Any], None]:
        chunks: list[str] = []
        async for ev in self.stream(prompt, system_prompt=system_prompt):
            if "contentBlockDelta" in ev:
                delta = ev["contentBlockDelta"].get("delta", {})
                if "text" in delta:
                    chunks.append(delta["text"])
        yield {"output": output_model.model_validate_json("".join(chunks))}

    async def stream(
        self,
        messages: Messages,
        tool_specs: list[ToolSpec] | None = None,
        system_prompt: str | None = None,
        *,
        tool_choice: ToolChoice | None = None,
        system_prompt_content: list[SystemContentBlock] | None = None,
        invocation_state: dict[str, Any] | None = None,
        model_state: dict[str, Any] | None = None,
        dynamic_trailing_blocks: int = 0,
        cancel_signal: threading.Event | None = None,
        **kwargs: Any,
    ) -> AsyncIterable[StreamEvent]:
        latency_ms = float(self._config.get("latency_ms", 0.0))
        if latency_ms > 0:
            await asyncio.sleep(latency_ms / 1000.0)
        if cancel_signal is not None and cancel_signal.is_set():
            return

        specs = tool_specs or []
        if self._responder is not None:
            step = self._responder(messages, specs, system_prompt or "")
        else:
            with self._lock:
                if self._cursor < len(self._steps):
                    step = self._steps[self._cursor]
                    self._cursor += 1
                else:
                    step = {"text": "stub-complete"}

        yield {"messageStart": {"role": "assistant"}}
        if "tool_calls" in step:
            for call in step["tool_calls"]:
                tu_id = f"tu_{uuid.uuid4().hex[:8]}"
                yield {
                    "contentBlockStart": {
                        "start": {"toolUse": {"name": call["name"], "toolUseId": tu_id}}
                    }
                }
                yield {
                    "contentBlockDelta": {
                        "delta": {"toolUse": {"input": json.dumps(call.get("input", {}))}}
                    }
                }
                yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
        else:
            text = str(step.get("text", ""))
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": text}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}

        yield {
            "metadata": {
                "usage": {"inputTokens": 20, "outputTokens": 10, "totalTokens": 30},
                "metrics": {"latencyMs": 1},
            }
        }


class StubModelFactory(ModelProviderFactory):
    """Test factory returning fresh SequenceStubModel instances per agent."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        orchestrator_responder: StepResponder | None = None,
        specialist_responder: StepResponder | None = None,
        latency_ms: float = 0.0,
    ) -> None:
        super().__init__(settings or Settings())
        self._orchestrator_responder = orchestrator_responder
        self._specialist_responder = specialist_responder
        self._latency_ms = latency_ms

    def build(
        self,
        role: Literal["orchestrator", "specialist"] = "orchestrator",
        *,
        decision_model: DecisionModel | None = None,
    ) -> Model | ModelRouter:
        responder = (
            self._orchestrator_responder
            if role == "orchestrator"
            else self._specialist_responder
        )
        return SequenceStubModel(responder=responder, latency_ms=self._latency_ms)


def latest_turn_prompt_and_results(messages: Messages) -> tuple[str, dict[str, list[str]]]:
    """Extract the latest user prompt and tool outputs from Strands conversation messages."""
    start = 0
    for idx, msg in enumerate(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content", [])
        if any("text" in b for b in content) and not any("toolResult" in b for b in content):
            start = idx

    turn = messages[start:]
    prompt = ""
    if turn:
        prompt = "\n".join(b["text"] for b in turn[0].get("content", []) if "text" in b)

    id_to_name: dict[str, str] = {}
    results: dict[str, list[str]] = {}
    for msg in turn:
        for block in msg.get("content", []):
            if "toolUse" in block:
                tu = block["toolUse"]
                id_to_name[tu.get("toolUseId", "")] = tu.get("name", "")
            elif "toolResult" in block:
                tr = block["toolResult"]
                name = id_to_name.get(tr.get("toolUseId", ""), "unknown")
                texts = [
                    item["text"]
                    for item in tr.get("content", [])
                    if isinstance(item, dict) and "text" in item
                ]
                results.setdefault(name, []).append("\n".join(texts))
    return prompt, results
