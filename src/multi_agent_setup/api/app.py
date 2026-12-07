"""FastAPI service exposing the Strands multi-agent orchestrator with disconnect cancellation."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from multi_agent_setup.agents.orchestrator import AgentSystemFactory
from multi_agent_setup.config import Settings


class ChatRequest(BaseModel):
    """Inbound chat turn payload."""

    user_id: str = Field(min_length=1, examples=["user-123"])
    session_id: str = Field(min_length=1, examples=["sess-abc"])
    message: str = Field(min_length=1)
    request_id: str | None = Field(default=None)


class ChatResponse(BaseModel):
    """Structured multi-agent response including loop trace and shared working memory."""

    answer: str
    stop_reason: str
    user_id: str
    session_id: str
    working_memory: dict[str, Any]
    loop_trace: list[dict[str, Any]]
    metrics: dict[str, Any]


def create_app(
    settings: Settings | None = None,
    factory: AgentSystemFactory | None = None,
) -> FastAPI:
    """Create the FastAPI ASGI app suitable for uvicorn, ECS/EKS, Cloud Run, or AgentCore."""
    resolved_settings = settings or Settings()
    shared_factory = factory or AgentSystemFactory(resolved_settings)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.factory = shared_factory
        yield

    app = FastAPI(
        title="Strands Multi-Agent Service",
        version="0.1.0",
        lifespan=lifespan,
    )
    # Also bind immediately so ASGI tests that do not invoke lifespan still resolve factory.
    app.state.factory = shared_factory

    @app.get("/healthz")
    async def healthz(request: Request) -> dict[str, Any]:
        active_factory: AgentSystemFactory = request.app.state.factory
        return {
            "status": "ok",
            "model_provider": active_factory.settings.model_provider,
            "decision_provider": active_factory.settings.decision_provider,
            "storage_backend": active_factory.settings.storage_backend,
            "memory_backend": active_factory.settings.memory_backend,
            "rag_mode": active_factory.settings.rag_mode,
        }

    @app.get("/v1/agents")
    async def list_agents(request: Request) -> dict[str, Any]:
        active_factory: AgentSystemFactory = request.app.state.factory
        specs = active_factory.registry.list_specs()
        return {
            "orchestrator": "main_orchestrator",
            "subagents": [
                {
                    "name": s.name,
                    "description": s.description,
                    "routing_hint": s.routing_hint,
                    "delegate": s.delegate,
                }
                for s in specs
            ],
        }

    @app.post("/v1/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        active_factory: AgentSystemFactory = request.app.state.factory
        cancel_signal = threading.Event()

        async def _watch_disconnect() -> None:
            try:
                while not cancel_signal.is_set():
                    if await request.is_disconnected():
                        cancel_signal.set()
                        return
                    await asyncio.sleep(0.1)
            except asyncio.CancelledError:
                return

        watcher = asyncio.create_task(_watch_disconnect())
        try:
            output = await active_factory.invoke(
                payload.message,
                user_id=payload.user_id,
                session_id=payload.session_id,
                request_id=payload.request_id,
                cancel_signal=cancel_signal,
            )
            return ChatResponse(
                answer=output.answer,
                stop_reason=output.stop_reason,
                user_id=output.user_id,
                session_id=output.session_id,
                working_memory=output.working_memory,
                loop_trace=[entry.to_dict() for entry in output.loop_trace],
                metrics=output.metrics,
            )
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail="Agent invocation timed out") from exc
        finally:
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher

    return app
