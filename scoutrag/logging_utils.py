"""Structured JSON-lines logging for ScoutRAG query observability."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scoutrag.config import get_settings

logger = logging.getLogger("scoutrag")


def log_question_event(
    *,
    question: str,
    route: str,
    coverage: dict[str, Any],
    planner_queries: list[str],
    target_domains: list[str],
    fetched_pages: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    latency_ms: int,
    llm_provider: str,
    llm_model: str,
    log_path: Path | None = None,
) -> None:
    """Append one JSONL telemetry record per /ask or CLI query."""
    path = log_path or get_settings().log_path
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "route": route,
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "coverage": coverage,
        "planner_queries": planner_queries,
        "target_domains": target_domains,
        "fetched_pages": fetched_pages,
        "citations": citations,
        "latency_ms": latency_ms,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
