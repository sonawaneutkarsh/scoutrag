# ScoutRAG 2-Minute Demo Script

Target runtime: ~2 minutes. Works with **no API key set** (`SCOUTRAG_LLM` unset, local Ollama `qwen2.5:7b` + CPU `all-MiniLM-L6-v2` + `sqlite-vec`).

---

## 0:00–0:20 — Setup

> "We're starting with an empty index. Watch ScoutRAG search for documentation and build an index as it goes."

- Show terminal with no API keys active:
  ```bash
  unset GEMINI_API_KEY SCOUTRAG_LLM
  scoutrag serve
  ```
- Open `http://127.0.0.1:8000` in the browser.
- Switch to the **Index** tab to show `0` sources and `0` chunks (or click **Clear Index**).

---

## 0:20–1:00 — The Fetch (Empty Index → Active Exploration)

- Switch back to the **Ask** tab.
- Ask a specific question about a fresh/niche library with no pre-built index:
  > *"How do you configure timeouts in Python HTTPX?"*
- Point out what happens in the UI / server logs:
  1. **Coverage Gate** inspects the index first: `hits: 0`, `best_similarity: 0.0000` → routes to **EXPLORE**, never answering from nothing.
  2. **Exploration Planner** (`qwen2.5:7b`) emits 2–4 focused search queries and searches DuckDuckGo HTML (zero search API keys).
  3. **Polite Playwright Fetcher** checks `robots.txt`, respects per-host rate limits (1s gap), and fetches up to 8 live pages, showing each fetched URL and HTTP status.

---

## 1:00–1:40 — The Cited Answer & Index Reuse

- Show the **FETCHED** verdict badge (`hits: 0`, `best_similarity: 0.0000`).
- Open an inline citation such as `[1]`. ScoutRAG checks that it points to a retrieved excerpt with an indexed URL. Compare the answer with the page yourself to see which claims it supports.
- Switch briefly to the **Index** tab to show those pages are now persisted locally with chunk counts and fetch timestamps.
- Switch back to **Ask** and submit a closely related follow-up:
  > *"How do you disable timeouts or set separate connect and read timeouts in HTTPX?"*
- Point out the verdict badge flips to **INDEX**:
  - `hits >= 3` and `best_similarity >= 0.45`
  - **0 new pages fetched**
  - Answered straight from the index built by question #1, still with verified `[n]` citations.

---

## 1:40–2:00 — Punchline

> "If no valid citation remains, ScoutRAG says *'I could not find that in the sources I fetched.'* with zero citations. One valid reference is enough to return an answer, so check the source before relying on each claim."
