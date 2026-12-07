"""Deterministic Strands Model implementation for testing the real Agent Loop offline.

Yields genuine Strands ``StreamEvent`` payloads (``messageStart``, ``contentBlockStart``,
``contentBlockDelta``, ``contentBlockStop``, ``messageStop``, ``metadata``) so every hook,
middleware stage, session snapshot, RAG retrieval, working-memory handoff, and concurrency
guard executes identically to Bedrock or Vertex AI with zero external API keys.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import uuid
from collections.abc import AsyncGenerator, AsyncIterable
from typing import Any, Literal, TypeVar

from pydantic import BaseModel
from strands.models.model import Model
from strands.types.content import Messages, SystemContentBlock
from strands.types.streaming import StreamEvent
from strands.types.tools import ToolChoice, ToolSpec

T = TypeVar("T", bound=BaseModel)

_INFRA_TOOLS = frozenset(
    {
        "read_working_memory",
        "write_working_memory",
        "search_memory",
        "search_knowledge_base",
        "lookup_tenant_usage",
        "list_active_incidents",
        "evaluate_capacity_headroom",
    }
)

_STOPWORDS = frozenset(
    {
        "about",
        "agent",
        "agents",
        "and",
        "for",
        "from",
        "into",
        "specialized",
        "specialist",
        "that",
        "the",
        "this",
        "tool",
        "use",
        "with",
        "your",
    }
)


class ScriptedLoopModel(Model):
    """Deterministic Strands Model exercising tool-calling, routing, and multi-turn loops."""

    def __init__(
        self,
        model_id: str = "scripted-v1",
        role: Literal["auto", "orchestrator", "specialist"] = "auto",
        latency_ms: float = 0.0,
    ) -> None:
        self._config: dict[str, Any] = {
            "model_id": model_id,
            "role": role,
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
        # Minimal implementation satisfying Model ABC; delegates to default JSON generation.
        text_chunks: list[str] = []
        async for event in self.stream(prompt, system_prompt=system_prompt):
            if "contentBlockDelta" in event:
                delta = event["contentBlockDelta"].get("delta", {})
                if "text" in delta:
                    text_chunks.append(delta["text"])
        raw = "".join(text_chunks)
        yield {"output": output_model.model_validate_json(raw)}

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
        plan = self._plan_next_step(messages, specs, system_prompt or "")

        yield {"messageStart": {"role": "assistant"}}

        if plan["kind"] == "tool_calls":
            for call in plan["calls"]:
                tool_use_id = f"tu_{uuid.uuid4().hex[:10]}"
                yield {
                    "contentBlockStart": {
                        "start": {
                            "toolUse": {
                                "name": call["name"],
                                "toolUseId": tool_use_id,
                            }
                        }
                    }
                }
                yield {
                    "contentBlockDelta": {
                        "delta": {
                            "toolUse": {
                                "input": json.dumps(call["input"]),
                            }
                        }
                    }
                }
                yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
        else:
            text = plan["text"]
            yield {"contentBlockStart": {"start": {}}}
            # Stream in two chunks to exercise streaming delta accumulation
            midpoint = max(1, len(text) // 2)
            for chunk in (text[:midpoint], text[midpoint:]):
                if chunk:
                    yield {"contentBlockDelta": {"delta": {"text": chunk}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}

        input_tokens = max(24, sum(len(json.dumps(m, default=str)) // 4 for m in messages))
        output_tokens = max(16, len(json.dumps(plan)) // 4)
        yield {
            "metadata": {
                "usage": {
                    "inputTokens": input_tokens,
                    "outputTokens": output_tokens,
                    "totalTokens": input_tokens + output_tokens,
                },
                "metrics": {"latencyMs": int(max(1.0, latency_ms))},
            }
        }

    def _plan_next_step(
        self,
        messages: Messages,
        tool_specs: list[ToolSpec],
        system_prompt: str,
    ) -> dict[str, Any]:
        turn_messages = self._slice_current_turn(messages)
        user_text, injected_context = self._extract_user_and_injected(turn_messages)
        called_tools, tool_results = self._collect_turn_tool_activity(turn_messages)
        tool_map = {spec["name"]: spec for spec in tool_specs}

        # Deterministic test hook for forcing an infinite tool loop (used to test limits/quotas)
        if "[FORCE_TOOL_LOOP]" in user_text and tool_specs:
            target_tool = (
                "read_working_memory"
                if "read_working_memory" in tool_map
                else tool_specs[0]["name"]
            )
            return {
                "kind": "tool_calls",
                "calls": [{"name": target_tool, "input": {}}],
            }

        role = self._detect_role(tool_map, system_prompt)
        if role == "orchestrator":
            return self._plan_orchestrator(user_text, tool_map, called_tools, tool_results)
        if role == "knowledge_specialist":
            return self._plan_knowledge_specialist(
                user_text, injected_context, tool_map, called_tools, tool_results
            )
        if role == "operations_specialist":
            return self._plan_operations_specialist(
                user_text, tool_map, called_tools, tool_results
            )
        return self._plan_generic_specialist(
            user_text, injected_context, tool_map, called_tools, tool_results, system_prompt
        )

    def _detect_role(self, tool_map: dict[str, ToolSpec], system_prompt: str) -> str:
        configured = self._config.get("role", "auto")
        if configured == "orchestrator":
            return "orchestrator"
        if "search_knowledge_base" in tool_map or "knowledge_specialist" in system_prompt.lower():
            return "knowledge_specialist"
        if "lookup_tenant_usage" in tool_map or "operations_specialist" in system_prompt.lower():
            return "operations_specialist"
        if configured == "specialist":
            return "generic_specialist"
        specialist_tools = [name for name in tool_map if name not in _INFRA_TOOLS]
        if specialist_tools or "orchestrator" in system_prompt.lower():
            return "orchestrator"
        return "generic_specialist"

    def _plan_orchestrator(
        self,
        user_text: str,
        tool_map: dict[str, ToolSpec],
        called_tools: list[str],
        tool_results: dict[str, list[str]],
    ) -> dict[str, Any]:
        specialist_tools = {
            name: spec for name, spec in tool_map.items() if name not in _INFRA_TOOLS
        }
        desired = self._select_specialists(user_text, specialist_tools)

        # Dispatch specialists sequentially so Specialist 1 can write SharedWorkingMemory
        # before Specialist 2 reads it on the next orchestrator turn.
        for spec_name in desired:
            if spec_name not in called_tools:
                spec = tool_map[spec_name]
                props = spec.get("inputSchema", {}).get("json", {}).get("properties", {})
                if "input" in props:
                    payload = {"input": user_text}
                elif "query" in props:
                    payload = {"query": user_text}
                elif props:
                    payload = {next(iter(props)): user_text}
                else:
                    payload = {"input": user_text}
                return {
                    "kind": "tool_calls",
                    "calls": [{"name": spec_name, "input": payload}],
                }

        if not tool_results:
            return {
                "kind": "text",
                "text": (
                    f"Handled directly by Main Orchestrator without subagent delegation. "
                    f"Request received: {user_text}"
                ),
            }

        sections: list[str] = ["Orchestrated multi-agent response:"]
        for name, outputs in tool_results.items():
            combined = "\n".join(outputs).strip()
            sections.append(f"[{name}]\n{combined}")
        return {"kind": "text", "text": "\n\n".join(sections)}

    def _select_specialists(
        self,
        user_text: str,
        specialist_tools: dict[str, ToolSpec],
    ) -> list[str]:
        lower = user_text.lower()
        selected: list[str] = []

        ops_keywords = (
            "tenant",
            "acme",
            "globex",
            "initech",
            "usage",
            "metric",
            "metrics",
            "incident",
            "incidents",
            "load",
            "capacity",
            "headroom",
            "database",
            "rps",
            "status",
            "health",
            "quota",
        )
        knowledge_keywords = (
            "sla",
            "policy",
            "policies",
            "architecture",
            "rag",
            "strands",
            "bedrock",
            "vertex",
            "agentcore",
            "cloud run",
            "memory",
            "hook",
            "hooks",
            "middleware",
            "guideline",
            "guidelines",
            "rule",
            "rules",
            "latency",
            "budget",
            "docs",
            "explain",
            "compare",
            "how",
        )

        # Run operations_specialist before knowledge_specialist when both match
        if "operations_specialist" in specialist_tools and any(k in lower for k in ops_keywords):
            selected.append("operations_specialist")
        if "knowledge_specialist" in specialist_tools and any(
            k in lower for k in knowledge_keywords
        ):
            selected.append("knowledge_specialist")

        # Match any dynamically registered custom specialist via name or description keywords
        prompt_tokens = set(re.findall(r"[a-z0-9_]+", lower))
        for name, spec in specialist_tools.items():
            if name in ("operations_specialist", "knowledge_specialist"):
                continue
            desc = (spec.get("description") or "").lower()
            candidate_tokens = {
                tok
                for tok in re.findall(r"[a-z0-9]+", f"{name.replace('_', ' ')} {desc}")
                if len(tok) >= 3 and tok not in _STOPWORDS
            }
            if name.lower() in lower or (prompt_tokens & candidate_tokens):
                selected.append(name)

        return selected

    def _plan_knowledge_specialist(
        self,
        user_text: str,
        injected_context: str,
        tool_map: dict[str, ToolSpec],
        called_tools: list[str],
        tool_results: dict[str, list[str]],
    ) -> dict[str, Any]:
        # In RAG_MODE="tool" or "hybrid", call search_knowledge_base (or search_memory) first
        if "search_knowledge_base" in tool_map and "search_knowledge_base" not in called_tools:
            return {
                "kind": "tool_calls",
                "calls": [{"name": "search_knowledge_base", "input": {"query": user_text}}],
            }
        if "search_memory" in tool_map and "search_memory" not in called_tools:
            return {
                "kind": "tool_calls",
                "calls": [{"name": "search_memory", "input": {"query": user_text}}],
            }
        if "read_working_memory" in tool_map and "read_working_memory" not in called_tools:
            return {
                "kind": "tool_calls",
                "calls": [{"name": "read_working_memory", "input": {}}],
            }
        if "write_working_memory" in tool_map and "write_working_memory" not in called_tools:
            summary_payload = self._build_knowledge_summary(
                user_text, injected_context, tool_results
            )
            return {
                "kind": "tool_calls",
                "calls": [
                    {
                        "name": "write_working_memory",
                        "input": {
                            "key": "knowledge_guidance",
                            "value": summary_payload,
                            "author": "knowledge_specialist",
                        },
                    }
                ],
            }

        summary = self._build_knowledge_summary(user_text, injected_context, tool_results)
        return {"kind": "text", "text": summary}

    def _build_knowledge_summary(
        self,
        user_text: str,
        injected_context: str,
        tool_results: dict[str, list[str]],
    ) -> str:
        retrieved = (
            tool_results.get("search_knowledge_base")
            or tool_results.get("search_memory")
            or []
        )
        parts: list[str] = ["Knowledge Specialist Findings:"]
        if retrieved:
            parts.append("Retrieved via RAG Tool:\n" + "\n".join(retrieved))
        if injected_context:
            parts.append("Retrieved via Pre-Model Context Injection:\n" + injected_context)
        if not retrieved and not injected_context:
            parts.append(f"No matching knowledge documents found for: {user_text}")
        wm_notes = tool_results.get("read_working_memory")
        if wm_notes:
            parts.append("Observed Shared Working Memory:\n" + "\n".join(wm_notes))
        return "\n\n".join(parts)

    def _plan_operations_specialist(
        self,
        user_text: str,
        tool_map: dict[str, ToolSpec],
        called_tools: list[str],
        tool_results: dict[str, list[str]],
    ) -> dict[str, Any]:
        tenant_id = self._extract_tenant_id(user_text)

        if "lookup_tenant_usage" in tool_map and "lookup_tenant_usage" not in called_tools:
            return {
                "kind": "tool_calls",
                "calls": [{"name": "lookup_tenant_usage", "input": {"tenant_id": tenant_id}}],
            }
        if "list_active_incidents" in tool_map and "list_active_incidents" not in called_tools:
            return {
                "kind": "tool_calls",
                "calls": [{"name": "list_active_incidents", "input": {"tenant_id": tenant_id}}],
            }
        if "write_working_memory" in tool_map and "write_working_memory" not in called_tools:
            ops_payload = json.dumps(
                {
                    "tenant_id": tenant_id,
                    "usage": tool_results.get("lookup_tenant_usage", []),
                    "incidents": tool_results.get("list_active_incidents", []),
                }
            )
            return {
                "kind": "tool_calls",
                "calls": [
                    {
                        "name": "write_working_memory",
                        "input": {
                            "key": "tenant_ops_snapshot",
                            "value": ops_payload,
                            "author": "operations_specialist",
                        },
                    }
                ],
            }

        usage_txt = "\n".join(tool_results.get("lookup_tenant_usage", []))
        incidents_txt = "\n".join(tool_results.get("list_active_incidents", []))
        return {
            "kind": "text",
            "text": (
                f"Operations Specialist Report (tenant={tenant_id}):\n"
                f"Usage Metrics: {usage_txt}\n"
                f"Active Incidents: {incidents_txt}"
            ),
        }

    def _plan_generic_specialist(
        self,
        user_text: str,
        injected_context: str,
        tool_map: dict[str, ToolSpec],
        called_tools: list[str],
        tool_results: dict[str, list[str]],
        system_prompt: str,
    ) -> dict[str, Any]:
        # Call any custom tool once if present
        for name, spec in tool_map.items():
            if name in _INFRA_TOOLS or name in called_tools:
                continue
            props = spec.get("inputSchema", {}).get("json", {}).get("properties", {})
            tool_input = {next(iter(props)): user_text} if props else {}
            return {"kind": "tool_calls", "calls": [{"name": name, "input": tool_input}]}

        header = system_prompt.splitlines()[0] if system_prompt else "Custom Specialist"
        findings = [f"{k}: {' | '.join(v)}" for k, v in tool_results.items()]
        extra = f"\nTool outputs: {'; '.join(findings)}" if findings else ""
        ctx = f"\nInjected context: {injected_context}" if injected_context else ""
        return {
            "kind": "text",
            "text": f"{header} processed request '{user_text}'.{extra}{ctx}",
        }

    @staticmethod
    def _extract_tenant_id(text: str) -> str:
        lower = text.lower()
        for known in ("acme-prod", "globex-eu", "initech-dev"):
            if known in lower:
                return known
        match = re.search(r"\btenant[-_: ]?([a-z0-9-]+)\b", lower)
        if match:
            raw_id = match.group(1)
            return raw_id if raw_id.startswith("tenant-") else f"tenant-{raw_id}"
        return "acme-prod"

    @staticmethod
    def _slice_current_turn(messages: Messages) -> Messages:
        last_human_idx = 0
        for idx, msg in enumerate(messages):
            if msg.get("role") != "user":
                continue
            content = msg.get("content", [])
            has_text = any("text" in block for block in content)
            has_tool_result = any("toolResult" in block for block in content)
            if has_text and not has_tool_result:
                last_human_idx = idx
        return messages[last_human_idx:]

    @staticmethod
    def _extract_user_and_injected(turn_messages: Messages) -> tuple[str, str]:
        user_parts: list[str] = []
        injected_parts: list[str] = []
        for idx, msg in enumerate(turn_messages):
            if msg.get("role") != "user":
                continue
            for block in msg.get("content", []):
                text = block.get("text")
                if not text:
                    continue
                if (
                    "<knowledge_context>" in text
                    or "<memory" in text
                    or "<long_term_memory>" in text
                ):
                    injected_parts.append(text.strip())
                elif idx == 0:
                    user_parts.append(text.strip())
        return "\n".join(user_parts).strip(), "\n".join(injected_parts).strip()

    @staticmethod
    def _collect_turn_tool_activity(
        turn_messages: Messages,
    ) -> tuple[list[str], dict[str, list[str]]]:
        id_to_name: dict[str, str] = {}
        called_names: list[str] = []
        results: dict[str, list[str]] = {}

        for msg in turn_messages:
            for block in msg.get("content", []):
                if "toolUse" in block:
                    tu = block["toolUse"]
                    tu_id = tu.get("toolUseId", "")
                    tu_name = tu.get("name", "unknown")
                    id_to_name[tu_id] = tu_name
                    called_names.append(tu_name)
                elif "toolResult" in block:
                    tr = block["toolResult"]
                    tu_name = id_to_name.get(tr.get("toolUseId", ""), "unknown")
                    texts: list[str] = []
                    for item in tr.get("content", []):
                        if isinstance(item, dict) and "text" in item:
                            texts.append(item["text"])
                        elif isinstance(item, dict) and "json" in item:
                            texts.append(json.dumps(item["json"]))
                    results.setdefault(tu_name, []).append("\n".join(texts))

        return called_names, results
