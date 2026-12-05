"""Polite, bounded headless Playwright fetcher for ScoutRAG.

Hard invariants:
- Never fetches more than `max_pages_per_question` (8) pages per question.
- Enforces `page_timeout_ms` (15,000 ms) per page.
- Serializes requests per host with >= 1.0s gap between requests to the same host.
- Fetches and enforces `robots.txt` once per host per question; disallowed paths are never fetched.
- On HTTP 429, backs off politely and stops fetching that host for the remainder of the question.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup, NavigableString
from playwright.async_api import Browser, BrowserContext, Playwright, async_playwright

from scoutrag.config import Settings, get_settings
from scoutrag.logging_utils import logger

FETCH_USER_AGENT = "ScoutRAG/0.1 (+https://github.com/sonawaneutkarsh/scoutrag)"
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 "
    "ScoutRAG/0.1"
)


@dataclass(frozen=True)
class FetchedPage:
    url: str
    status: int
    fetched_at: datetime
    title: str
    text: str


def extract_main_text(html: str) -> tuple[str, str]:
    """Extract (title, main_text) from HTML, stripping nav/ads/scripts/chrome."""
    soup = BeautifulSoup(html, "lxml")

    title = ""
    if soup.title and soup.title.string:
        title = " ".join(soup.title.string.split())

    for tag in soup.select(
        "script, style, noscript, svg, iframe, template, "
        "nav, header, footer, aside, form, "
        "[role='navigation'], [role='banner'], [role='contentinfo'], [role='complementary'], "
        ".advertisement, .ad-banner, .ads, .cookie-banner, .cookie-consent, "
        ".sphinxsidebar, .wy-nav-side, .md-sidebar, .md-header, .md-footer, "
        ".sidebar, .navbar, .toc"
    ):
        tag.decompose()

    # Prefer semantic primary content containers when substantial.
    container = None
    for sel in ("main", "article", "[role='main']", ".document", ".md-content", "#content"):
        cand = soup.select_one(sel)
        if cand is not None:
            txt = cand.get_text(" ", strip=True)
            if len(txt) >= 120:
                container = cand
                break

    if container is None:
        container = soup.body or soup

    # Preserve inline formatting in code blocks and paragraphs without splitting every
    # syntax-highlighted <span> onto its own line.
    for pre in container.find_all("pre"):
        pre_text = pre.get_text()
        pre.replace_with(NavigableString(f"\n{pre_text}\n"))
    for br in container.find_all("br"):
        br.replace_with(NavigableString("\n"))
    for block in container.find_all(
        ["p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "blockquote", "dt", "dd"]
    ):
        block.insert_after(NavigableString("\n"))

    raw_text = container.get_text()
    lines = [" ".join(line.split()) for line in raw_text.splitlines()]
    non_empty = [line for line in lines if line]
    cleaned = "\n".join(non_empty)
    return title, cleaned


class WebFetcher:
    """Reusable headless Chromium fetcher with per-host rate limiting and robots.txt compliance."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._loop_id: int | None = None
        self._lifecycle_lock: asyncio.Lock | None = None
        self._lifecycle_lock_loop_id: int | None = None

    def _get_lifecycle_lock(self) -> asyncio.Lock:
        cur_loop = id(asyncio.get_running_loop())
        if self._lifecycle_lock is None or self._lifecycle_lock_loop_id != cur_loop:
            self._lifecycle_lock = asyncio.Lock()
            self._lifecycle_lock_loop_id = cur_loop
        return self._lifecycle_lock

    async def start(self) -> None:
        cur_loop = id(asyncio.get_running_loop())
        async with self._get_lifecycle_lock():
            if self._browser is not None and self._loop_id == cur_loop:
                return
            if self._browser is not None and self._loop_id != cur_loop:
                # Re-attach cleanly when tests or CLI start a fresh event loop.
                self._browser = None
                self._playwright = None

            self._playwright = await async_playwright().start()
            self._browser = await self._playwright.chromium.launch(headless=True)
            self._loop_id = cur_loop

    async def close(self) -> None:
        cur_loop = id(asyncio.get_running_loop())
        if self._browser is None and self._playwright is None:
            return
        if self._loop_id != cur_loop:
            self._browser = None
            self._playwright = None
            self._loop_id = None
            return
        try:
            if self._browser is not None:
                await self._browser.close()
        finally:
            self._browser = None
            if self._playwright is not None:
                await self._playwright.stop()
            self._playwright = None
            self._loop_id = None

    async def _check_robots(
        self,
        http_client: httpx.AsyncClient,
        scheme: str,
        netloc: str,
        last_host_req: dict[str, float],
        blocked_hosts: set[str],
    ) -> RobotFileParser | None:
        """Fetch and parse robots.txt once per host; returns None when allow-all."""
        robots_url = f"{scheme}://{netloc}/robots.txt"
        last_ts = last_host_req.get(netloc)
        if last_ts is not None:
            gap = self.settings.per_host_delay_s - (time.monotonic() - last_ts)
            if gap > 0:
                await asyncio.sleep(gap)

        last_host_req[netloc] = time.monotonic()
        try:
            resp = await http_client.get(
                robots_url,
                headers={"User-Agent": FETCH_USER_AGENT},
                follow_redirects=True,
            )
        except httpx.HTTPError as exc:
            logger.info("robots.txt unreachable for %s (%s); allowing fetch.", netloc, exc)
            return None

        if resp.status_code == 429:
            logger.warning("HTTP 429 on %s; backing off and blocking host %s.", robots_url, netloc)
            await asyncio.sleep(1.5)
            blocked_hosts.add(netloc)
            return None

        if resp.status_code in (401, 403):
            rp = RobotFileParser()
            rp.parse(["User-agent: *", "Disallow: /"])
            return rp

        if resp.status_code >= 400:
            # 404 / 410 / 5xx on robots.txt -> no disallow rules.
            return None

        rp = RobotFileParser()
        rp.parse(resp.text.splitlines())
        return rp

    async def fetch_urls(self, urls: list[str]) -> list[FetchedPage]:
        """Fetch up to max_pages_per_question (8) candidate URLs politely."""
        if not urls:
            return []

        await self.start()
        assert self._browser is not None

        max_pages = min(8, self.settings.max_pages_per_question)
        timeout_ms = self.settings.page_timeout_ms
        host_delay = self.settings.per_host_delay_s

        # Deduplicate while preserving candidate order.
        deduped_urls: list[str] = []
        seen_urls: set[str] = set()
        for u in urls:
            if u not in seen_urls:
                seen_urls.add(u)
                deduped_urls.append(u)

        indexed_urls = list(enumerate(deduped_urls))
        url_iter = iter(indexed_urls)
        iter_lock = asyncio.Lock()
        budget_lock = asyncio.Lock()
        host_locks: dict[str, asyncio.Lock] = {}
        last_host_req: dict[str, float] = {}
        robots_cache: dict[str, RobotFileParser | None] = {}
        blocked_hosts: set[str] = set()

        pages_attempted = 0
        results: list[tuple[int, FetchedPage]] = []
        results_lock = asyncio.Lock()

        context: BrowserContext = await self._browser.new_context(user_agent=BROWSER_USER_AGENT)
        http_client = httpx.AsyncClient(timeout=5.0)

        async def _reserve_slot() -> bool:
            nonlocal pages_attempted
            async with budget_lock:
                if pages_attempted >= max_pages:
                    return False
                pages_attempted += 1
                return True

        async def _worker() -> None:
            while True:
                async with budget_lock:
                    if pages_attempted >= max_pages:
                        return
                async with iter_lock:
                    item = next(url_iter, None)
                if item is None:
                    return
                orig_idx, url = item

                parsed = urlparse(url)
                if parsed.scheme not in ("http", "https") or not parsed.netloc:
                    continue
                host = parsed.netloc.lower()

                lock = host_locks.setdefault(host, asyncio.Lock())
                async with lock:
                    if host in blocked_hosts:
                        logger.info("Skipping %s (host %s blocked after 429)", url, host)
                        continue

                    if host not in robots_cache:
                        robots_cache[host] = await self._check_robots(
                            http_client, parsed.scheme, host, last_host_req, blocked_hosts
                        )
                    if host in blocked_hosts:
                        continue

                    rp = robots_cache[host]
                    if rp is not None and not rp.can_fetch(FETCH_USER_AGENT, url):
                        logger.info("Skipping %s (disallowed by robots.txt)", url)
                        continue

                    if not await _reserve_slot():
                        return

                    # Enforce >= 1s gap between requests to the same host.
                    last_ts = last_host_req.get(host)
                    if last_ts is not None:
                        gap = host_delay - (time.monotonic() - last_ts)
                        if gap > 0:
                            await asyncio.sleep(gap)

                    last_host_req[host] = time.monotonic()
                    page = await context.new_page()
                    status = 0
                    title = ""
                    text = ""
                    recorded_url = url
                    try:
                        resp = await page.goto(
                            url,
                            wait_until="domcontentloaded",
                            timeout=timeout_ms,
                        )
                        status = resp.status if resp is not None else 0

                        if status == 429:
                            retry_after = 0.0
                            if resp is not None:
                                ra = resp.headers.get("retry-after", "")
                                try:
                                    retry_after = float(ra)
                                except ValueError:
                                    retry_after = 0.0
                            backoff = min(max(retry_after, 1.0), 3.0)
                            logger.warning(
                                "HTTP 429 from %s; backing off %.1fs and stopping fetches to %s.",
                                url,
                                backoff,
                                host,
                            )
                            blocked_hosts.add(host)
                            await asyncio.sleep(backoff)
                        elif 200 <= status < 400:
                            if page.url and page.url.startswith("http"):
                                recorded_url = page.url.split("#", 1)[0]
                            html = await page.content()
                            title, text = extract_main_text(html)
                            # Only wait for networkidle if DOM content looks like an unhydrated JS shell.
                            if len(text) < 250:
                                try:
                                    await page.wait_for_load_state("networkidle", timeout=1200)
                                    html = await page.content()
                                    title, text = extract_main_text(html)
                                except Exception:
                                    pass
                    except Exception as exc:
                        logger.warning("Playwright failed fetching %s: %s", url, exc)
                    finally:
                        last_host_req[host] = time.monotonic()
                        await page.close()

                fetched = FetchedPage(
                    url=recorded_url,
                    status=status,
                    fetched_at=datetime.now(timezone.utc),
                    title=title,
                    text=text,
                )
                async with results_lock:
                    results.append((orig_idx, fetched))
                logger.info(
                    "fetched url=%s status=%d chars=%d",
                    recorded_url,
                    status,
                    len(text),
                )

        try:
            worker_count = min(4, max(1, len(deduped_urls)))
            await asyncio.gather(*[_worker() for _ in range(worker_count)])
        finally:
            await http_client.aclose()
            await context.close()

        results.sort(key=lambda pair: pair[0])
        return [pair[1] for pair in results[:max_pages]]
