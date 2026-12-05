"""FastAPI server and static UI mount for ScoutRAG."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from scoutrag.config import Settings, get_settings
from scoutrag.llm import LLMConfigError, LLMRequestError
from scoutrag.pipeline import ScoutRAGAgent
from scoutrag.planner import SearchUnavailableError

UI_PATH = Path(__file__).resolve().parent.parent / "ui" / "index.html"


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        agent = ScoutRAGAgent(settings or get_settings())
        app_instance.state.agent = agent
        try:
            yield
        finally:
            await agent.close()

    app_instance = FastAPI(
        title="ScoutRAG",
        description="Active-exploration RAG agent that fetches live sources when coverage is thin.",
        version="0.1.0",
        lifespan=lifespan,
    )

    def _get_agent() -> ScoutRAGAgent:
        agent = getattr(app_instance.state, "agent", None)
        if agent is None:
            agent = ScoutRAGAgent(settings or get_settings())
            app_instance.state.agent = agent
        return agent

    @app_instance.get("/")
    @app_instance.get("/ui")
    @app_instance.get("/ui/index.html")
    async def serve_ui() -> FileResponse:
        if not UI_PATH.exists():
            raise HTTPException(status_code=404, detail="ui/index.html not found")
        return FileResponse(UI_PATH, media_type="text/html")

    @app_instance.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app_instance.post("/ask")
    async def ask(req: AskRequest) -> dict[str, Any]:
        agent = _get_agent()
        try:
            return await agent.ask(req.question)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LLMConfigError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except SearchUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except LLMRequestError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app_instance.get("/index")
    async def get_index() -> dict[str, Any]:
        agent = _get_agent()
        return agent.index.list_sources()

    @app_instance.delete("/index")
    async def delete_index() -> dict[str, Any]:
        agent = _get_agent()
        counts = agent.index.clear()
        return {"cleared": True, **counts}

    return app_instance


app = create_app()
