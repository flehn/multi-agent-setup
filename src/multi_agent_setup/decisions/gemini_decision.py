"""Google Gemini Decisions API adapter (gemini-decision-1) for Strands DecisionModel."""

from __future__ import annotations

import json
import math
import os
import re
import time
from typing import Any

import httpx
from strands.decisions import (
    DecisionInput,
    DecisionMetadata,
    DecisionModel,
    DecisionResult,
    Question,
    Uncertain,
)
from strands.types.event_loop import Usage
from strands.types.exceptions import (
    ContextWindowOverflowException,
    ModelThrottledException,
    StructuredOutputException,
)

_DEFAULT_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/decisions"
_DEFAULT_MODEL_ID = "gemini-decision-1"
_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _serialize_blocks(blocks: list[Any]) -> str:
    parts: list[str] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        if "text" in block and isinstance(block["text"], str):
            parts.append(block["text"])
        elif "json" in block:
            parts.append(json.dumps(block["json"], default=str))
        elif "toolUse" in block:
            tu = block["toolUse"]
            parts.append(
                f"[toolUse {tu.get('name', 'unknown')}] "
                f"{json.dumps(tu.get('input', {}), default=str)}"
            )
        elif "toolResult" in block:
            tr = block["toolResult"]
            inner = _serialize_blocks(list(tr.get("content", [])))
            status = tr.get("status", "unknown")
            parts.append(f"[toolResult status={status}] {inner}".strip())
    return "\n".join(p for p in parts if p).strip()


def serialize_decision_input(state: DecisionInput) -> str:
    """Serialize Strands DecisionInput (str, ContentBlocks, or Messages) into text."""
    if isinstance(state, str):
        cleaned = state.strip()
        if not cleaned:
            raise ValueError("Decision input text cannot be empty.")
        return cleaned

    if not isinstance(state, list) or not state:
        raise ValueError(
            "Decision input must be a non-empty string, content block list, or messages."
        )

    first = state[0]
    if isinstance(first, dict) and "role" in first and "content" in first:
        lines: list[str] = []
        for msg in state:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "user"))
            raw_content = msg.get("content")
            body = _serialize_blocks(raw_content) if isinstance(raw_content, list) else ""
            if body:
                lines.append(f"[{role}] {body}")
        text = "\n".join(lines).strip()
    else:
        text = _serialize_blocks(list(state))

    if not text:
        raise ValueError("Serialized decision input is empty.")
    return text


def _question_uncertainty(
    question: Question,
    default_min_confidence: float,
) -> tuple[bool, float]:
    uncertainty = question.get("uncertainty")
    if uncertainty is False:
        return False, 0.0
    if isinstance(uncertainty, dict) and "min_confidence" in uncertainty:
        return True, float(uncertainty["min_confidence"])
    return True, default_min_confidence


class GeminiDecisionModel(DecisionModel):
    """Strands DecisionModel backed by Google's Gemini Decisions API (``gemini-decision-1``)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model_id: str = _DEFAULT_MODEL_ID,
        endpoint: str = _DEFAULT_ENDPOINT,
        default_min_confidence: float = 0.5,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        resolved_key = (api_key or "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
        if not resolved_key:
            raise ValueError(
                "GeminiDecisionModel requires an API key: pass api_key or set GEMINI_API_KEY."
            )
        if not math.isfinite(default_min_confidence) or not 0.0 <= default_min_confidence <= 1.0:
            raise ValueError("default_min_confidence must be in [0.0, 1.0].")
        resolved_model = model_id.strip()
        if not resolved_model:
            raise ValueError("GeminiDecisionModel model_id must be a non-empty string.")

        self._api_key = resolved_key
        self.model_id = resolved_model
        self.endpoint = endpoint
        self.default_min_confidence = default_min_confidence
        self._http_client = http_client

    async def _ask(
        self,
        state: DecisionInput,
        questions: dict[str, Question],
        **kwargs: Any,
    ) -> DecisionResult:
        serialized_input = serialize_decision_input(state)
        wire_questions: dict[str, dict[str, Any]] = {}
        wire_to_orig: dict[str, str] = {}
        single_choice_shortcuts: dict[str, str] = {}

        for idx, (qid, question) in enumerate(questions.items()):
            choices = question["choices"]
            if isinstance(choices, list) and len(choices) == 1:
                single_choice_shortcuts[qid] = choices[0]
                continue

            wire_key = qid if _KEY_RE.match(qid) else f"q_{idx}"
            while wire_key in wire_to_orig:
                wire_key = f"q_{idx}_{len(wire_to_orig)}"
            wire_to_orig[wire_key] = qid

            if choices == "boolean":
                wire_questions[wire_key] = {
                    "type": "noul",
                    "instructions": question["question"],
                }
            else:
                wire_questions[wire_key] = {
                    "type": "choice",
                    "instructions": question["question"],
                    "criteria": {opt: "" for opt in choices},
                }

        started = time.perf_counter()
        parsed_answers: dict[str, bool | str | Uncertain] = dict(single_choice_shortcuts)
        probabilities: dict[str, dict[str, float]] = {
            qid: {choice: 1.0} for qid, choice in single_choice_shortcuts.items()
        }
        confidences: dict[str, float] = {qid: 1.0 for qid in single_choice_shortcuts}
        usage = Usage(inputTokens=0, outputTokens=0, totalTokens=0)

        if wire_questions:
            payload = {
                "model": self.model_id,
                "input": serialized_input,
                "questions": wire_questions,
            }
            headers = {
                "x-goog-api-key": self._api_key,
                "Content-Type": "application/json",
            }
            if self._http_client is not None:
                response = await self._http_client.post(
                    self.endpoint, json=payload, headers=headers
                )
            else:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    response = await client.post(self.endpoint, json=payload, headers=headers)

            if response.status_code in (429, 503, 529):
                raise ModelThrottledException(
                    f"Gemini Decisions API throttled ({response.status_code})"
                )
            if response.status_code == 413:
                raise ContextWindowOverflowException(
                    "Gemini Decisions API input exceeded token limit."
                )
            response.raise_for_status()

            data = response.json()
            raw_answers = data.get("answers")
            if not isinstance(raw_answers, dict):
                raise StructuredOutputException(
                    "Gemini Decisions API response missing 'answers' object."
                )

            for wire_key, orig_qid in wire_to_orig.items():
                if wire_key not in raw_answers or not isinstance(raw_answers[wire_key], dict):
                    raise StructuredOutputException(
                        f"Gemini Decisions API omitted answer for question '{orig_qid}'."
                    )
                ans = raw_answers[wire_key]
                question = questions[orig_qid]
                allow_uncertain, min_conf = _question_uncertainty(
                    question, self.default_min_confidence
                )

                if question["choices"] == "boolean":
                    if "noul" not in ans:
                        raise StructuredOutputException(
                            f"Missing 'noul' probability for boolean question '{orig_qid}'."
                        )
                    p_yes = float(ans["noul"])
                    conf = float(ans.get("confidence", max(p_yes, 1.0 - p_yes)))
                    probabilities[orig_qid] = {
                        "true": p_yes,
                        "false": round(1.0 - p_yes, 6),
                    }
                    confidences[orig_qid] = conf
                    if allow_uncertain and conf < min_conf:
                        parsed_answers[orig_qid] = Uncertain(
                            reason=f"confidence {conf:.2f} < {min_conf:.2f}"
                        )
                    else:
                        parsed_answers[orig_qid] = p_yes >= 0.5
                else:
                    chosen = ans.get("choice")
                    allowed = question["choices"]
                    if not isinstance(chosen, str) or chosen not in allowed:
                        raise StructuredOutputException(
                            f"Invalid choice '{chosen}' returned for '{orig_qid}'."
                        )
                    raw_probs = ans.get("probabilities") or {
                        chosen: float(ans.get("confidence", 1.0))
                    }
                    dist = {str(k): float(v) for k, v in raw_probs.items()}
                    conf = float(ans.get("confidence", dist.get(chosen, 0.0)))
                    probabilities[orig_qid] = dist
                    confidences[orig_qid] = conf
                    if allow_uncertain and conf < min_conf:
                        parsed_answers[orig_qid] = Uncertain(
                            reason=f"confidence {conf:.2f} < {min_conf:.2f}"
                        )
                    else:
                        parsed_answers[orig_qid] = chosen

            raw_usage = data.get("usage") or {}
            input_tokens = int(
                raw_usage.get("total_input_tokens")
                or raw_usage.get("input_tokens")
                or raw_usage.get("promptTokenCount")
                or 0
            )
            usage = Usage(inputTokens=input_tokens, outputTokens=0, totalTokens=input_tokens)

        latency_ms = max(0, int((time.perf_counter() - started) * 1000))
        return DecisionResult(
            answers=parsed_answers,
            metadata=DecisionMetadata(
                latency_ms=latency_ms,
                provider_name="google-gemini-decisions",
                model_id=self.model_id,
                probabilities=probabilities,
                confidence=confidences,
            ),
            usage=usage,
        )
