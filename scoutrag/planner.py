"""Exploration planner + search backends (DuckDuckGo HTML default, opt-in Common Crawl / Brave).

Trade-offs:
- Default (`duckduckgo`): DuckDuckGo HTML (`html.duckduckgo.com/html/`) keeps the core demo
  100% keyless. If DDG returns HTTP 202 or a human-verification challenge, ScoutRAG stops
  immediately (never retries, never falls back to another DDG endpoint, never bypasses)
  and raises `SearchUnavailableError` so callers never mistake a search outage for an
  unanswerable question.
- Opt-in (`SCOUTRAG_SEARCH=commoncrawl`): Resolves the latest crawl index from
  `collinfo.json` and queries Common Crawl's open CDX index with `target_domains`. Free and
  keyless, at the cost of snapshot latency (weeks old) and URL-pattern matching rather than
  full-text relevance ranking — returns no candidates if the planner names no domains.
- Opt-in (`SCOUTRAG_SEARCH_API_KEY` or `SCOUTRAG_SEARCH=brave`): Sanctioned Brave Search JSON API.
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

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
CC_USER_AGENT = "ScoutRAG/0.1 (+https://github.com/sonawaneutkarsh/scoutrag)"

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
    ".xml",
    ".txt",
)

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "docs",
    "documentation",
    "does",
    "for",
    "from",
    "how",
    "in",
    "into",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "use",
    "used",
    "using",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "according",
}

_CC_INDEX_CACHE: dict[str, str] = {}
_CC_DOMAIN_CACHE: dict[tuple[str, str], list[str]] = {}


class SearchUnavailableError(RuntimeError):
    """Raised when the configured search backend is blocked, challenged, or unreachable."""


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
- Make queries keyword-rich and preserve specific nouns, module/feature names, or section names from the question (e.g. 'faq', 'sandbox', 'installation', 'proxyfix', 'blueprints', 'extensions', 'mod_wsgi').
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


def _sanitize_candidate_url(raw_url: str, *, unwrap_ddg: bool = False) -> str | None:
    if not raw_url:
        return None
    href = raw_url.strip()
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)

    if unwrap_ddg and "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg:
            href = unquote(uddg[0])
            parsed = urlparse(href)
        else:
            return None

    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    if unwrap_ddg and "duckduckgo.com" in parsed.netloc.lower():
        return None
    if parsed.path.lower().endswith(_SKIP_EXTENSIONS):
        return None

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
            clean = _sanitize_candidate_url(href, unwrap_ddg=True)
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
        or "select all squares" in lower
    )


async def _fetch_ddg_query(
    client: httpx.AsyncClient,
    ddg_url: str,
    query: str,
    *,
    max_results: int = 8,
) -> list[str]:
    """Query DuckDuckGo HTML once; stop immediately on HTTP 202 or any anti-bot challenge."""
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://html.duckduckgo.com/",
    }

    try:
        resp = await client.post(
            ddg_url,
            data={"q": query, "kl": "us-en"},
            headers=headers,
            follow_redirects=True,
        )
    except httpx.HTTPError as exc:
        raise SearchUnavailableError(
            f"Search unavailable: DuckDuckGo HTML request failed ({type(exc).__name__})."
        ) from exc

    if resp.status_code == 202 or _is_challenge_response(resp.text):
        raise SearchUnavailableError(
            "Search unavailable: DuckDuckGo HTML returned an HTTP 202 / anti-bot verification challenge. "
            "Set SCOUTRAG_SEARCH=commoncrawl or SCOUTRAG_SEARCH_API_KEY, or retry from an unchallenged network."
        )

    if resp.status_code != 200:
        raise SearchUnavailableError(
            f"Search unavailable: DuckDuckGo HTML returned HTTP {resp.status_code}."
        )

    return parse_ddg_html(resp.text, max_results=max_results)


async def _fetch_brave_query(
    client: httpx.AsyncClient,
    brave_url: str,
    api_key: str,
    query: str,
    *,
    max_results: int = 8,
) -> list[str]:
    """Query the opt-in Brave Search API (`web.results[].url`)."""
    headers = {
        "Accept": "application/json",
        "X-Subscription-Token": api_key,
    }
    params = {
        "q": query,
        "count": str(min(20, max(1, max_results))),
    }
    try:
        resp = await client.get(brave_url, params=params, headers=headers)
    except httpx.HTTPError as exc:
        raise SearchUnavailableError(
            f"Search unavailable: Brave Search API request failed ({type(exc).__name__})."
        ) from exc

    if resp.status_code in (401, 403):
        raise SearchUnavailableError(
            f"Search unavailable: Brave Search API rejected SCOUTRAG_SEARCH_API_KEY (HTTP {resp.status_code})."
        )
    if resp.status_code != 200:
        raise SearchUnavailableError(
            f"Search unavailable: Brave Search API returned HTTP {resp.status_code}."
        )

    try:
        payload = resp.json()
    except ValueError as exc:
        raise SearchUnavailableError(
            "Search unavailable: Brave Search API returned invalid JSON."
        ) from exc

    results = payload.get("web", {}).get("results", [])
    if not isinstance(results, list):
        return []

    urls: list[str] = []
    seen: set[str] = set()
    for item in results:
        if not isinstance(item, dict):
            continue
        raw_url = item.get("url")
        if not isinstance(raw_url, str):
            continue
        clean = _sanitize_candidate_url(raw_url, unwrap_ddg=False)
        if clean and clean not in seen:
            seen.add(clean)
            urls.append(clean)
            if len(urls) >= max_results:
                break
    return urls


def _extract_cc_keywords(queries: list[str], target_domains: list[str]) -> list[str]:
    domain_tokens: set[str] = set()
    for dom in target_domains:
        for part in re.split(r"[.\-]+", dom.lower()):
            if part:
                domain_tokens.add(part)

    keywords: list[str] = []
    seen: set[str] = set()
    for q in queries:
        # Remove any site: clauses or domain strings before tokenizing keywords.
        cleaned_q = re.sub(r"site:\S+", " ", q.lower())
        for tok in re.findall(r"[a-z0-9_]+", cleaned_q):
            if len(tok) < 3 or tok in _STOPWORDS or tok in domain_tokens:
                continue
            if tok not in seen:
                seen.add(tok)
                keywords.append(tok)
    return keywords


def parse_cc_cdx_lines(raw_text: str) -> list[str]:
    """Parse newline-delimited JSON captures from Common Crawl's CDX index API."""
    urls: list[str] = []
    seen: set[str] = set()
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        status = obj.get("status")
        if status is not None and str(status).strip() != "200":
            continue
        raw_url = obj.get("url")
        if not isinstance(raw_url, str):
            continue
        clean = _sanitize_candidate_url(raw_url, unwrap_ddg=False)
        if not clean:
            continue
        parsed = urlparse(clean)
        # Skip tracking/referral duplicates that flood Common Crawl domain captures.
        if parsed.query and any(
            k in parsed.query.lower() for k in ("ref=", "utm_", "highlight=", "featured_on=")
        ):
            continue
        if clean not in seen:
            seen.add(clean)
            urls.append(clean)
    return urls


async def _cc_get_with_retry(
    client: httpx.AsyncClient,
    url: str,
    *,
    params: dict[str, str] | None = None,
    max_attempts: int = 5,
) -> httpx.Response:
    """GET Common Crawl index endpoint with polite backoff on transient 502/503/504."""
    last_exc: Exception | None = None
    last_resp: httpx.Response | None = None
    for attempt in range(max_attempts):
        try:
            resp = await client.get(
                url,
                params=params,
                headers={"User-Agent": CC_USER_AGENT, "Accept": "application/json"},
                follow_redirects=True,
            )
            last_resp = resp
            if resp.status_code in (502, 503, 504) and attempt < max_attempts - 1:
                await asyncio.sleep(min(2.0, 0.8 * (attempt + 1)))
                continue
            return resp
        except httpx.HTTPError as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                await asyncio.sleep(min(2.0, 0.8 * (attempt + 1)))
                continue
            raise SearchUnavailableError(
                f"Search unavailable: Common Crawl index request failed ({type(exc).__name__})."
            ) from exc

    if last_resp is not None:
        return last_resp
    raise SearchUnavailableError(f"Search unavailable: Common Crawl request failed ({last_exc}).")


async def _resolve_cc_index_url(client: httpx.AsyncClient, collinfo_url: str) -> str:
    cached = _CC_INDEX_CACHE.get(collinfo_url)
    if cached:
        return cached

    resp = await _cc_get_with_retry(client, collinfo_url)
    if resp.status_code != 200:
        raise SearchUnavailableError(
            f"Search unavailable: Common Crawl collinfo.json returned HTTP {resp.status_code}."
        )
    try:
        collections = resp.json()
    except ValueError as exc:
        raise SearchUnavailableError(
            "Search unavailable: Common Crawl collinfo.json returned invalid JSON."
        ) from exc

    if not isinstance(collections, list) or not collections or not isinstance(collections[0], dict):
        raise SearchUnavailableError(
            "Search unavailable: Common Crawl collinfo.json returned an empty or unexpected list."
        )

    latest = collections[0]
    cdx_api = latest.get("cdx-api")
    if isinstance(cdx_api, str) and cdx_api.startswith(("http://", "https://")):
        resolved = cdx_api
    else:
        crawl_id = str(latest.get("id", "")).strip()
        if not crawl_id:
            raise SearchUnavailableError(
                "Search unavailable: Common Crawl collinfo.json entry missing 'id' and 'cdx-api'."
            )
        parsed = urlparse(collinfo_url)
        resolved = f"{parsed.scheme}://{parsed.netloc}/{crawl_id}-index"

    _CC_INDEX_CACHE[collinfo_url] = resolved
    logger.info("commoncrawl resolved latest index=%s", resolved)
    return resolved


def _score_and_rank_cc_urls(urls: list[str], keywords: list[str]) -> list[str]:
    if not keywords:
        return urls

    scored: list[tuple[int, int, int, str]] = []
    for idx, url in enumerate(urls):
        parsed = urlparse(url)
        slug = (parsed.path + " " + parsed.query).lower()
        score = 0
        for kw in keywords:
            stem = kw[:5] if len(kw) >= 6 else kw
            if kw in slug:
                score += 3
            elif len(stem) >= 4 and stem in slug:
                score += 1
        not_latest = 1 if "/en/latest/" not in slug else 0
        # Slight preference for concise page paths over deep or giant index/changelog URLs when tied.
        scored.append((-score, -not_latest, len(parsed.path), idx, url))

    scored.sort()
    positive = [item[-1] for item in scored if item[0] < 0]
    if positive:
        # Return keyword-matched pages directly (avoiding padding with unrelated 200KB API/changelog pages);
        # only pad up to 3 pages if fewer than 2 matched so the index still gets multi-page breadth.
        rest = [item[-1] for item in scored if item[0] == 0]
        combined = positive[:6]
        if len(combined) < 2:
            combined.extend(rest[: 3 - len(combined)])
        return combined
    return [item[-1] for item in scored[:6]]


async def _search_commoncrawl(
    plan: ExplorationPlan,
    cfg: Settings,
    *,
    max_candidates: int = 8,
) -> list[str]:
    """Query Common Crawl CDX index using target_domains and query keywords.

    If the planner names no target_domains, returns [] immediately without falling back to DDG.
    """
    if not plan.target_domains:
        logger.info("commoncrawl: planner named no target_domains; returning 0 candidates.")
        return []

    keywords = _extract_cc_keywords(plan.queries, plan.target_domains)
    per_domain_urls: list[list[str]] = []

    async with httpx.AsyncClient(timeout=15.0) as client:
        cdx_api = await _resolve_cc_index_url(client, cfg.cc_collinfo_url)

        for d_idx, domain in enumerate(plan.target_domains):
            cache_key = (cdx_api, domain)
            cached_domain_urls = _CC_DOMAIN_CACHE.get(cache_key)
            if cached_domain_urls is not None:
                ranked = _score_and_rank_cc_urls(cached_domain_urls, keywords)
                per_domain_urls.append(ranked[:max_candidates])
                continue

            if d_idx > 0:
                await asyncio.sleep(0.4)

            domain_hits: list[str] = []
            seen_dom: set[str] = set()
            had_server_outage = False

            # Quick single <domain>/*<keyword>* probe (handles pattern-matching CDX/stubs)
            # with clean timeout > CC's 10s gateway timeout so we don't abort mid-flight.
            if keywords:
                try:
                    resp = await client.get(
                        cdx_api,
                        params={"url": f"{domain}/*{keywords[0]}*", "output": "json", "limit": "25"},
                        headers={"User-Agent": CC_USER_AGENT, "Accept": "application/json"},
                        timeout=11.5,
                        follow_redirects=True,
                    )
                    if resp.status_code == 200:
                        for u in parse_cc_cdx_lines(resp.text):
                            if u not in seen_dom:
                                seen_dom.add(u)
                                domain_hits.append(u)
                    elif resp.status_code >= 500:
                        had_server_outage = True
                except httpx.HTTPError:
                    pass

            # Live pywb CDX treats mid-string *keyword* as a literal prefix and returns 404;
            # fetch lightweight HTTP-200 domain captures (fl=url, filter=status:200) and cache per domain.
            if len(domain_hits) < 4:
                await asyncio.sleep(0.4)
                prefix_resp = await _cc_get_with_retry(
                    client,
                    cdx_api,
                    params={
                        "url": f"{domain}/*",
                        "matchType": "domain",
                        "output": "json",
                        "limit": "100",
                        "filter": "status:200",
                        "fl": "url",
                    },
                    max_attempts=6,
                )
                if prefix_resp.status_code == 200:
                    for u in parse_cc_cdx_lines(prefix_resp.text):
                        if u not in seen_dom:
                            seen_dom.add(u)
                            domain_hits.append(u)
                    had_server_outage = False
                    if domain_hits:
                        _CC_DOMAIN_CACHE[cache_key] = list(domain_hits)
                elif prefix_resp.status_code >= 500:
                    had_server_outage = True

            if had_server_outage and not domain_hits:
                raise SearchUnavailableError(
                    f"Search unavailable: Common Crawl CDX index failed for domain {domain}."
                )

            ranked = _score_and_rank_cc_urls(domain_hits, keywords)
            logger.info(
                "commoncrawl domain=%s keywords=%s hits=%d",
                domain,
                keywords[:4],
                len(ranked),
            )
            per_domain_urls.append(ranked[:max_candidates])

    merged: list[str] = []
    seen: set[str] = set()
    max_len = max((len(lst) for lst in per_domain_urls), default=0)
    for pos in range(max_len):
        for lst in per_domain_urls:
            if pos < len(lst):
                u = lst[pos]
                if u not in seen:
                    seen.add(u)
                    merged.append(u)
                    if len(merged) >= max_candidates:
                        return merged
    return merged


def _resolve_search_backend(cfg: Settings) -> str:
    backend = cfg.search_backend
    if backend == "commoncrawl":
        return "commoncrawl"
    if backend == "brave" or (backend == "" and cfg.search_api_key):
        if not cfg.search_api_key:
            raise SearchUnavailableError(
                "Search unavailable: SCOUTRAG_SEARCH=brave requires SCOUTRAG_SEARCH_API_KEY to be set."
            )
        return "brave"
    if backend in ("", "duckduckgo"):
        return "duckduckgo"
    raise SearchUnavailableError(
        f"Search unavailable: unsupported SCOUTRAG_SEARCH={backend!r}. "
        "Expected 'duckduckgo', 'commoncrawl', or 'brave'."
    )


async def search_candidate_urls(
    plan: ExplorationPlan,
    settings: Settings | None = None,
    *,
    per_query_limit: int = 6,
) -> list[str]:
    """Run planned queries against DuckDuckGo HTML (default), Common Crawl, or Brave Search."""
    cfg = settings or get_settings()
    backend_name = _resolve_search_backend(cfg)

    if backend_name == "commoncrawl":
        return await _search_commoncrawl(plan, cfg)

    effective_queries: list[str] = []
    for q in plan.queries[:4]:
        if plan.target_domains:
            site_clause = " OR ".join(f"site:{d}" for d in plan.target_domains)
            effective_queries.append(f"{site_clause} {q}")
        else:
            effective_queries.append(q)

    logger.info("search backend=%s queries=%d", backend_name, len(effective_queries))

    per_query_urls: list[list[str]] = []
    async with httpx.AsyncClient(timeout=15.0) as client:
        for idx, query in enumerate(effective_queries):
            if idx > 0 and cfg.ddg_pause_s > 0:
                await asyncio.sleep(cfg.ddg_pause_s)
            if backend_name == "brave":
                urls = await _fetch_brave_query(
                    client,
                    cfg.brave_search_url,
                    cfg.search_api_key,
                    query,
                    max_results=per_query_limit,
                )
            else:
                urls = await _fetch_ddg_query(
                    client,
                    cfg.ddg_html_url,
                    query,
                    max_results=per_query_limit,
                )
            logger.info("search backend=%s query=%r hits=%d", backend_name, query, len(urls))
            per_query_urls.append(urls)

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
