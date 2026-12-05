"""End-to-end orchestration pipeline for ScoutRAG."""

from __future__ import annotations

import time
from typing import Any

from scoutrag.answerer import synthesize_answer
from scoutrag.config import Settings, get_settings
from scoutrag.coverage import evaluate_coverage
from scoutrag.fetcher import WebFetcher
from scoutrag.indexer import VectorIndex
from scoutrag.llm import get_llm_client
from scoutrag.logging_utils import log_question_event, logger
from scoutrag.planner import plan_exploration, search_candidate_urls


class ScoutRAGAgent:
    """Active-exploration RAG agent coordinating coverage -> plan -> fetch -> index -> answer."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.index = VectorIndex(self.settings)
        self.fetcher = WebFetcher(self.settings)

    async def start(self) -> None:
        await self.fetcher.start()

    async def close(self) -> None:
        await self.fetcher.close()

    async def ask(self, question: str) -> dict[str, Any]:
        clean_q = question.strip()
        if not clean_q:
            raise ValueError("Question must not be empty.")

        t0 = time.perf_counter()
        # Resolve LLM early so invalid SCOUTRAG_LLM=gemini config fails immediately.
        llm = get_llm_client(self.settings)

        coverage = evaluate_coverage(clean_q, self.index, self.settings)
        planner_queries: list[str] = []
        target_domains: list[str] = []
        fetched_pages: list[dict[str, Any]] = []

        explored = False
        if coverage.verdict == "INDEX":
            ans = await synthesize_answer(clean_q, self.index, llm, self.settings)
            if ans.route == "answered":
                route = "index"
            else:
                logger.info(
                    "coverage verdict=INDEX could not answer from existing chunks; falling back to EXPLORE"
                )
                explored = True
        else:
            explored = True

        if explored:
            plan = await plan_exploration(clean_q, coverage, llm)
            planner_queries = plan.queries
            target_domains = plan.target_domains

            candidate_urls = await search_candidate_urls(plan, self.settings)
            pages = await self.fetcher.fetch_urls(candidate_urls)
            fetched_pages = [{"url": p.url, "status": p.status} for p in pages]

            for page in pages:
                if 200 <= page.status < 400 and len(page.text.strip()) >= 40:
                    self.index.index_page(
                        url=page.url,
                        status=page.status,
                        title=page.title,
                        text=page.text,
                        fetched_at=page.fetched_at,
                    )

            ans = await synthesize_answer(clean_q, self.index, llm, self.settings)
            route = "not_found" if ans.route == "not_found" else "fetched"

        latency_ms = int((time.perf_counter() - t0) * 1000)
        cov_dict = coverage.to_dict()

        log_question_event(
            question=clean_q,
            route=route,
            coverage=cov_dict,
            planner_queries=planner_queries,
            target_domains=target_domains,
            fetched_pages=fetched_pages,
            citations=ans.citations,
            latency_ms=latency_ms,
            llm_provider=llm.provider_name,
            llm_model=llm.model_name,
            log_path=self.settings.log_path,
        )

        logger.info(
            "ask completed route=%s fetched=%d citations=%d latency_ms=%d",
            route,
            len(fetched_pages),
            len(ans.citations),
            latency_ms,
        )

        return {
            "answer": ans.answer,
            "route": route,
            "coverage": cov_dict,
            "fetched_pages": fetched_pages,
            "citations": ans.citations,
            "latency_ms": latency_ms,
            "queries": planner_queries,
        }
