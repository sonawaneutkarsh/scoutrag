"""Exploration planner + DuckDuckGo HTML search for ScoutRAG.

Trade-off: Uses DuckDuckGo HTML (`html.duckduckgo.com/html/`) instead of a paid search API
so ScoutRAG runs with zero search API keys or billing. This relies on standard HTTP parsing
and polite pauses/backoff; we never implement anti-bot or CAPTCHA workarounds.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from urllib.parse import parse_qs, unquote, urlparse, urlunparse

import httpx
from bs4 import BeautifulSoup

from scoutrag.config import Settings, get_settings
from scoutrag.coverage import CoverageResult
from scoutrag.llm import LLMClient
from scoutrag.logging_utils import logger

DDG_HTML_URL = "https://html.duckduckgo.com/html/"
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

_SKIP_EXTENSIONS = (
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".tgz",
    ".whl",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".mp4",
    ".mp3",
    ".exe",
    ".dmg",
)

PLANNER_SYSTEM_PROMPT = """You are ScoutRAG's web exploration planner.
The local vector index has insufficient coverage to answer the user's question.
Produce a concise JSON search plan so a headless web fetcher can retrieve authoritative pages.

Output MUST be a single JSON object with EXACTLY these keys:
{
  "queries": ["2 to 4 concise web search queries"],
  "target_domains": ["optional domain(s) ONLY if the question explicitly names a domain/site, else []"],
  "stop_if": "one sentence describing when fetched pages are sufficient to stop"
}

Rules:
- Emit 2 to 4 queries (never more than 4).
- Make queries keyword-rich and search-engine friendly (include exact library/product names and key terms).
- Leave "target_domains" as [] unless the user's question literally names a specific website or domain.
- Output valid JSON only, with no markdown fences or commentary."""


@dataclass(frozen=True)
class ExplorationPlan:
    queries: list[str]
    target_domains: list[str]
    stop_if: str


def _extract_json_object(raw: str) -> dict[str, object] | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


def _sanitize_question_query(question: str) -> str:
    cleaned = re.sub(r"[^\w\s.\-/:+]", " ", question).strip()
    cleaned = " ".join(cleaned.split())
    return cleaned[:160] if cleaned else question.strip()[:160]


def _normalize_domain(raw_domain: str) -> str | None:
    d = raw_domain.strip().lower()
    if not d:
        return None
    if "://" in d:
        d = urlparse(d).netloc
    d = d.split("/")[0].strip(".")
    if "." not in d or " " in d:
        return None
    return d


async def plan_exploration(
    question: str,
    coverage: CoverageResult,
    llm: LLMClient,
) -> ExplorationPlan:
    """Make one LLM call to generate <=4 search queries and optional target domains."""
    user_prompt = (
        f"Question: {question}\n\n"
        f"Local index coverage summary:\n{coverage.thin_summary()}\n\n"
        "Return the JSON exploration plan now."
    )
    raw = await llm.chat(
        PLANNER_SYSTEM_PROMPT,
        user_prompt,
        json_mode=True,
        temperature=0.0,
    )
    parsed = _extract_json_object(raw) or {}

    raw_queries = parsed.get("queries")
    queries: list[str] = []
    if isinstance(raw_queries, list):
        seen: set[str] = set()
        for item in raw_queries:
            if not isinstance(item, str):
                continue
            q = " ".join(item.strip().strip('"').split())
            if q and q.lower() not in seen:
                seen.add(q.lower())
                queries.append(q)
            if len(queries) >= 4:
                break

    if not queries:
        queries = [_sanitize_question_query(question)]

    # Keep target_domains grounded: only keep domains that look valid AND appear in the question.
    q_lower = question.lower()
    target_domains: list[str] = []
    raw_domains = parsed.get("target_domains")
    if isinstance(raw_domains, list):
        for item in raw_domains:
            if not isinstance(item, str):
                continue
            dom = _normalize_domain(item)
            if dom and dom in q_lower and dom not in target_domains:
                target_domains.append(dom)

    stop_if_raw = parsed.get("stop_if")
    stop_if = (
        " ".join(str(stop_if_raw).split())
        if isinstance(stop_if_raw, str) and stop_if_raw.strip()
        else "Stop once fetched pages directly answer the question with verifiable facts."
    )

    logger.info(
        "planner queries=%s target_domains=%s stop_if=%r",
        queries,
        target_domains,
        stop_if,
    )
    return ExplorationPlan(
        queries=queries[:4],
        target_domains=target_domains,
        stop_if=stop_if,
    )


def _unwrap_ddg_url(href: str) -> str | None:
    if not href:
        return None
    href = href.strip()
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)

    # Unwrap DuckDuckGo redirect links like //duckduckgo.com/l/?uddg=https%3A%2F%2F...
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg:
            href = unquote(uddg[0])
            parsed = urlparse(href)
        else:
            return None

    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    if "duckduckgo.com" in parsed.netloc.lower():
        return None
    if parsed.path.lower().endswith(_SKIP_EXTENSIONS):
        return None

    # Drop fragment so identical pages with #anchors deduplicate cleanly.
    return urlunparse((parsed.scheme, parsed.netloc, parsed.path, parsed.params, parsed.query, ""))


def parse_ddg_html(html: str, *, max_results: int = 10) -> list[str]:
    """Extract clean result URLs from DuckDuckGo HTML response."""
    soup = BeautifulSoup(html, "lxml")
    urls: list[str] = []
    seen: set[str] = set()

    selectors = ["a.result__a", "a.result__url", ".result h2 a", ".web-result a"]
    for sel in selectors:
        for tag in soup.select(sel):
            href = tag.get("href")
            if not isinstance(href, str):
                continue
            clean = _unwrap_ddg_url(href)
            if clean and clean not in seen:
                seen.add(clean)
                urls.append(clean)
                if len(urls) >= max_results:
                    return urls
        if urls:
            break
    return urls


def _is_challenge_response(text: str) -> bool:
    lower = text.lower()
    return (
        ("anomaly" in lower and "challenge" in lower)
        or "confirm this search was made by a human" in lower
        or "bots use duckduckgo too" in lower
    )


async def _fetch_ddg_query(
    client: httpx.AsyncClient,
    query: str,
    *,
    max_results: int = 8,
) -> tuple[list[str], bool]:
    """Return (urls, blocked_by_challenge) for a single DuckDuckGo HTML query."""
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://html.duckduckgo.com/",
    }

    # Polite single backoff retry only for transient 429/503; never retry or bypass CAPTCHA challenges.
    for attempt in range(2):
        try:
            resp = await client.post(
                DDG_HTML_URL,
                data={"q": query, "kl": "us-en"},
                headers=headers,
                follow_redirects=True,
            )
        except httpx.HTTPError as exc:
            logger.warning("DuckDuckGo request failed for %r: %s", query, exc)
            return [], False

        if _is_challenge_response(resp.text):
            logger.warning(
                "DuckDuckGo returned an anti-bot human-verification challenge (HTTP %d) for %r; stopping search.",
                resp.status_code,
                query,
            )
            return [], True

        if resp.status_code == 200:
            return parse_ddg_html(resp.text, max_results=max_results), False

        if resp.status_code in (429, 503) and attempt == 0:
            logger.warning("DuckDuckGo HTTP %d for %r; pausing politely before one retry.", resp.status_code, query)
            await asyncio.sleep(2.5)
            continue

        logger.warning("DuckDuckGo HTTP %d for %r; skipping query.", resp.status_code, query)
        return [], False

    return [], False


async def search_candidate_urls(
    plan: ExplorationPlan,
    settings: Settings | None = None,
    *,
    per_query_limit: int = 6,
) -> list[str]:
    """Search DuckDuckGo HTML for each planned query and interleave URLs round-robin."""
    cfg = settings or get_settings()
    effective_queries: list[str] = []
    for q in plan.queries[:4]:
        if plan.target_domains:
            site_clause = " OR ".join(f"site:{d}" for d in plan.target_domains)
            effective_queries.append(f"{site_clause} {q}")
        else:
            effective_queries.append(q)

    per_query_urls: list[list[str]] = []
    async with httpx.AsyncClient(timeout=15.0) as client:
        for idx, query in enumerate(effective_queries):
            if idx > 0 and cfg.ddg_pause_s > 0:
                await asyncio.sleep(cfg.ddg_pause_s)
            urls, blocked = await _fetch_ddg_query(client, query, max_results=per_query_limit)
            logger.info("ddg query=%r hits=%d blocked=%s", query, len(urls), blocked)
            per_query_urls.append(urls)
            if blocked:
                break

    # Interleave round-robin so every query contributes to the bounded fetch budget.
    merged: list[str] = []
    seen: set[str] = set()
    max_len = max((len(lst) for lst in per_query_urls), default=0)
    for pos in range(max_len):
        for lst in per_query_urls:
            if pos < len(lst):
                u = lst[pos]
                if u not in seen:
                    seen.add(u)
                    merged.append(u)
    return merged
