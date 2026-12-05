"""Runtime configuration for ScoutRAG.

Settings are loaded on demand from environment variables so tests and CLI callers
can override paths or toggle the opt-in Gemini backend cleanly without module reload hacks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    db_path: Path
    log_path: Path
    llm_provider: str
    ollama_base_url: str
    ollama_model: str
    gemini_api_key: str
    gemini_model: str
    search_backend: str = ""
    search_api_key: str = ""
    ddg_html_url: str = "https://html.duckduckgo.com/html/"
    brave_search_url: str = "https://api.search.brave.com/res/v1/web/search"
    cc_collinfo_url: str = "https://index.commoncrawl.org/collinfo.json"
    embed_model: str = "all-MiniLM-L6-v2"
    # Deliberate deviation from ~500 tokens: all-MiniLM-L6-v2 silently truncates inputs
    # past 256 wordpiece tokens, so chunking at ~256 tokens (with 50-token overlap) keeps
    # 100% of every chunk represented in its embedding while top-5 retrieval still feeds
    # ~1,280 tokens of context to the synthesis model.
    chunk_size_tokens: int = 256
    chunk_overlap_tokens: int = 50
    hit_similarity_threshold: float = 0.35
    best_similarity_threshold: float = 0.45
    min_hits: int = 3
    coverage_top_k: int = 10
    answer_top_k: int = 5
    stale_after_days: int = 7
    max_pages_per_question: int = 8
    page_timeout_ms: int = 15_000
    per_host_delay_s: float = 1.0
    ddg_pause_s: float = 1.0


def get_settings() -> Settings:
    data_dir = Path(os.environ.get("SCOUTRAG_DATA_DIR", str(Path.home() / ".scoutrag"))).expanduser()
    db_path = Path(os.environ.get("SCOUTRAG_DB_PATH", str(data_dir / "scoutrag.db"))).expanduser()
    log_path = Path(os.environ.get("SCOUTRAG_LOG_PATH", str(data_dir / "queries.jsonl"))).expanduser()

    llm_provider = os.environ.get("SCOUTRAG_LLM", "").strip().lower()
    ollama_base_url = os.environ.get("SCOUTRAG_OLLAMA_URL", "http://localhost:11434").strip().rstrip("/")
    ollama_model = os.environ.get("SCOUTRAG_OLLAMA_MODEL", "qwen2.5:7b").strip() or "qwen2.5:7b"
    gemini_api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    gemini_model = os.environ.get("SCOUTRAG_GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    search_backend = os.environ.get("SCOUTRAG_SEARCH", "").strip().lower()
    search_api_key = os.environ.get("SCOUTRAG_SEARCH_API_KEY", "").strip()
    ddg_html_url = (
        os.environ.get("SCOUTRAG_DDG_URL", "https://html.duckduckgo.com/html/").strip()
        or "https://html.duckduckgo.com/html/"
    )
    brave_search_url = (
        os.environ.get("SCOUTRAG_BRAVE_URL", "https://api.search.brave.com/res/v1/web/search").strip()
        or "https://api.search.brave.com/res/v1/web/search"
    )
    cc_collinfo_url = (
        os.environ.get("SCOUTRAG_CC_COLLINFO_URL", "https://index.commoncrawl.org/collinfo.json").strip()
        or "https://index.commoncrawl.org/collinfo.json"
    )

    return Settings(
        data_dir=data_dir,
        db_path=db_path,
        log_path=log_path,
        llm_provider=llm_provider,
        ollama_base_url=ollama_base_url,
        ollama_model=ollama_model,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        search_backend=search_backend,
        search_api_key=search_api_key,
        ddg_html_url=ddg_html_url,
        brave_search_url=brave_search_url,
        cc_collinfo_url=cc_collinfo_url,
    )
