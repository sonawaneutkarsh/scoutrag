"""Deterministic component and local-server integration checks (real Ollama + Playwright + sqlite-vec)."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scoutrag.answerer import NOT_FOUND_ANSWER, verify_and_format_answer
from scoutrag.api import create_app
from scoutrag.cli import main as cli_main
from scoutrag.config import get_settings
from scoutrag.coverage import evaluate_coverage
from scoutrag.indexer import RetrievedChunk, VectorIndex
from scoutrag.llm import GeminiClient, LLMConfigError, OllamaClient, get_llm_client
from scoutrag.planner import (
    ExplorationPlan,
    _is_challenge_response,
    parse_cc_cdx_lines,
    parse_ddg_html,
    plan_exploration,
    search_candidate_urls,
)


def test_indexer_dedup_and_staleness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCOUTRAG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SCOUTRAG_DB_PATH", str(tmp_path / "scoutrag.db"))
    idx = VectorIndex(get_settings())

    text = " ".join(
        [
            "HTTPX enforces a default timeout of 5 seconds before raising TimeoutException.",
            "You can configure connect, read, write, and pool timeouts via httpx.Timeout.",
        ]
        * 25
    )

    first = idx.index_page(
        url="https://example.local/timeouts",
        status=200,
        title="Timeouts",
        text=text,
    )
    assert first["chunks_added"] >= 1
    assert first["chunks_reused"] == 0

    # Re-fetching identical page must add 0 new chunks.
    second = idx.index_page(
        url="https://example.local/timeouts",
        status=200,
        title="Timeouts",
        text=text,
    )
    assert second["chunks_added"] == 0
    assert second["chunks_reused"] == first["total_chunks"]

    assert len(idx.search("HTTPX default timeout", top_k=5)) >= 1

    # Simulate an 8-day-old stale page -> excluded from search, counted in stale_count.
    old_ts = datetime.now(timezone.utc) - timedelta(days=8)
    idx.index_page(
        url="https://example.local/timeouts",
        status=200,
        title="Timeouts",
        text=text,
        fetched_at=old_ts,
    )
    assert idx.search("HTTPX default timeout", top_k=5) == []
    listing = idx.list_sources()
    assert listing["stale_count"] == first["total_chunks"]
    assert listing["sources"][0]["stale"] is True


def test_coverage_gate_thresholds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCOUTRAG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SCOUTRAG_DB_PATH", str(tmp_path / "scoutrag.db"))
    idx = VectorIndex(get_settings())

    empty_cov = evaluate_coverage("How does HTTPX timeout work?", idx)
    assert empty_cov.verdict == "EXPLORE"
    assert empty_cov.hits == 0
    assert empty_cov.best_similarity == 0.0

    # Insert >= 3 distinct chunks matching HTTPX timeouts -> should hit INDEX.
    for i in range(4):
        idx.index_page(
            url=f"https://example.local/httpx-{i}",
            status=200,
            title=f"HTTPX Timeouts Part {i}",
            text=(
                f"Section {i}: HTTPX enforces a default 5 second timeout and raises TimeoutException. "
                "You can pass timeout=None to disable timeouts or httpx.Timeout(10.0, connect=60.0)."
            ),
        )
    full_cov = evaluate_coverage("What is HTTPX default timeout?", idx)
    assert full_cov.hits >= 3
    assert full_cov.best_similarity >= 0.45
    assert full_cov.verdict == "INDEX"


def test_answerer_citation_verification_and_refusal() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id=1,
            url="https://docs.example/a",
            title="Page A",
            chunk_index=0,
            content="HTTPX raises TimeoutException after 5 seconds.",
            fetched_at="2026-12-01T00:00:00+00:00",
            similarity=0.82,
        ),
        RetrievedChunk(
            chunk_id=2,
            url="https://docs.example/b",
            title="Page B",
            chunk_index=0,
            content="Use timeout=None to disable timeouts.",
            fetched_at="2026-12-01T00:00:00+00:00",
            similarity=0.75,
        ),
    ]
    known = {"https://docs.example/a", "https://docs.example/b"}

    # Valid + hallucinated [9] + unindexed raw URL -> strips bogus markers and preserves verified ones.
    res = verify_and_format_answer(
        "The default timeout is 5 seconds [1][9]. See https://invented.example/fake for more [2].",
        chunks,
        known,
    )
    assert res.route == "answered"
    assert res.citations == [
        {"n": 1, "url": "https://docs.example/a"},
        {"n": 2, "url": "https://docs.example/b"},
    ]
    assert "[9]" not in res.answer
    assert "invented.example" not in res.answer

    # Factual answer with NO valid citations -> forced refusal.
    forced = verify_and_format_answer("The default timeout is 5 seconds [9].", chunks, known)
    assert forced.route == "not_found"
    assert forced.answer == NOT_FOUND_ANSWER
    assert forced.citations == []


def test_ddg_parser_and_challenge_detection() -> None:
    sample_html = """
    <html><body>
      <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.python-httpx.org%2Fadvanced%2Ftimeouts%2F#top">HTTPX Timeouts</a>
      <a class="result__a" href="https://flask.palletsprojects.com/en/stable/quickstart/">Flask</a>
      <a class="result__a" href="https://example.com/file.pdf">PDF</a>
    </body></html>
    """
    urls = parse_ddg_html(sample_html)
    assert urls == [
        "https://www.python-httpx.org/advanced/timeouts/",
        "https://flask.palletsprojects.com/en/stable/quickstart/",
    ]
    assert _is_challenge_response("Unfortunately, bots use DuckDuckGo too. Please complete the following challenge to confirm this search was made by a human.")


def test_llm_routing_and_gemini_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCOUTRAG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SCOUTRAG_DB_PATH", str(tmp_path / "scoutrag.db"))

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("SCOUTRAG_LLM", raising=False)
    assert isinstance(get_llm_client(get_settings()), OllamaClient)

    # Key present without SCOUTRAG_LLM=gemini MUST still route to Ollama.
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-ignored-key")
    assert isinstance(get_llm_client(get_settings()), OllamaClient)

    # SCOUTRAG_LLM=gemini without key MUST fail loudly.
    monkeypatch.setenv("SCOUTRAG_LLM", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
        get_llm_client(get_settings())

    with TestClient(create_app(get_settings())) as client:
        err = client.post("/ask", json={"question": "Any question"})
        assert err.status_code == 400
        assert "GEMINI_API_KEY" in err.json()["detail"]

    # Both set -> GeminiClient selected.
    monkeypatch.setenv("GEMINI_API_KEY", "opt-in-key")
    assert isinstance(get_llm_client(get_settings()), GeminiClient)


def test_local_end_to_end_with_real_ollama_and_playwright(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify full pipeline (real Ollama qwen2.5:7b + Playwright + sqlite-vec + API + JSONL + CLI)
    against a local doc server, bypassing only external DDG search via monkeypatching candidate URLs."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("SCOUTRAG_LLM", raising=False)
    monkeypatch.setenv("SCOUTRAG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SCOUTRAG_DB_PATH", str(tmp_path / "scoutrag.db"))
    monkeypatch.setenv("SCOUTRAG_LOG_PATH", str(tmp_path / "queries.jsonl"))

    class DocHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            pages = {
                "/robots.txt": (200, "text/plain", "User-agent: *\nAllow: /\n"),
                "/overview": (
                    200,
                    "text/html",
                    "<html><head><title>ZephyrDB Overview</title></head><body><main>"
                    "<h1>ZephyrDB Overview</h1>"
                    "<p>ZephyrDB is a lightweight embedded engine whose default port is 7421.</p>"
                    "<p>ZephyrDB stores vector snapshots in files ending with .zvec.</p>"
                    "</main></body></html>",
                ),
                "/config": (
                    200,
                    "text/html",
                    "<html><head><title>ZephyrDB Config</title></head><body><main>"
                    "<h1>ZephyrDB Configuration</h1>"
                    "<p>To configure ZephyrDB timeouts, set zephyr_timeout_ms = 4500 in zephyr.toml.</p>"
                    "<p>Maximum batch size for ZephyrDB writes is 128 records per commit.</p>"
                    "</main></body></html>",
                ),
                "/storage": (
                    200,
                    "text/html",
                    "<html><head><title>ZephyrDB Storage</title></head><body><main>"
                    "<h1>ZephyrDB Storage</h1>"
                    "<p>ZephyrDB writes WAL segments with a 64 MB segment limit and uses .zvec snapshots.</p>"
                    "<p>Snapshots can be verified using the zephyr-check CLI utility.</p>"
                    "</main></body></html>",
                ),
            }
            if self.path in pages:
                code, ctype, text = pages[self.path]
                body = text.encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), DocHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"

        async def _local_candidates(plan, settings=None, **kwargs):
            return [f"{base}/overview", f"{base}/config", f"{base}/storage"]

        monkeypatch.setattr("scoutrag.pipeline.search_candidate_urls", _local_candidates)

        # Also check real Ollama planner output directly.
        import asyncio
        cov = evaluate_coverage("What port does ZephyrDB use?", VectorIndex(get_settings()))
        plan = asyncio.run(plan_exploration("What port does ZephyrDB use?", cov, get_llm_client(get_settings())))
        assert 1 <= len(plan.queries) <= 4

        with TestClient(create_app(get_settings())) as client:
            # 1. Static UI served cleanly.
            ui_resp = client.get("/")
            assert ui_resp.status_code == 200
            assert "ScoutRAG" in ui_resp.text

            # 2. Empty index -> fetched + cited answer with real qwen2.5:7b.
            r1 = client.post("/ask", json={"question": "What default port does ZephyrDB listen on and what file extension do snapshots use?"})
            assert r1.status_code == 200, r1.text
            d1 = r1.json()
            assert d1["route"] == "fetched"
            assert "7421" in d1["answer"]
            assert ".zvec" in d1["answer"]
            assert len(d1["citations"]) >= 1
            assert len(d1["fetched_pages"]) == 3

            # 3. Follow-up on same corpus -> INDEX reuse, 0 new fetches.
            r2 = client.post("/ask", json={"question": "What timeout setting and batch limit does ZephyrDB configure?"})
            assert r2.status_code == 200, r2.text
            d2 = r2.json()
            assert d2["route"] == "index"
            assert d2["fetched_pages"] == []
            assert "4500" in d2["answer"] or "128" in d2["answer"]
            assert len(d2["citations"]) >= 1

            # 4. Unanswerable question -> exact refusal, zero citations.
            r3 = client.post("/ask", json={"question": "Who is the CEO of ZephyrDB Cloud in 2031?"})
            assert r3.status_code == 200, r3.text
            d3 = r3.json()
            assert d3["route"] == "not_found"
            assert d3["answer"] == NOT_FOUND_ANSWER
            assert d3["citations"] == []

            # 5. GET /index and JSONL log verification.
            idx_data = client.get("/index").json()
            assert idx_data["total_sources"] == 3
            assert idx_data["stale_count"] == 0

            log_lines = Path(tmp_path / "queries.jsonl").read_text(encoding="utf-8").splitlines()
            assert len(log_lines) == 3
            assert json.loads(log_lines[0])["route"] == "fetched"
            assert json.loads(log_lines[1])["route"] == "index"
            assert json.loads(log_lines[2])["route"] == "not_found"

        # 6. CLI `scoutrag index --list` and `--clear`.
        assert cli_main(["index", "--list"]) == 0
        assert cli_main(["index", "--clear"]) == 0
        assert VectorIndex(get_settings()).list_sources()["total_sources"] == 0
    finally:
        server.shutdown()
        server.server_close()


def test_ddg_202_and_challenge_surface_search_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """When DDG HTML returns HTTP 202 or a challenge page, planner stops immediately (0 retries,
    0 DDG fallback calls) and both API (503) and CLI (exit 1) surface 'Search unavailable'."""
    ddg_requests: list[str] = []
    mode = {"response": "202"}

    class DDGStubHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            ddg_requests.append(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            if mode["response"] == "202":
                body = b"<html><body>Challenge required</body></html>"
                self.send_response(202)
            else:
                body = (
                    b"<html><body>Unfortunately, bots use DuckDuckGo too. "
                    b"Please complete the following challenge to confirm this search was made by a human."
                    b"</body></html>"
                )
                self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), DDGStubHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("SCOUTRAG_LLM", raising=False)
        monkeypatch.delenv("SCOUTRAG_SEARCH_API_KEY", raising=False)
        monkeypatch.setenv("SCOUTRAG_DATA_DIR", str(tmp_path))
        monkeypatch.setenv("SCOUTRAG_DB_PATH", str(tmp_path / "scoutrag.db"))
        monkeypatch.setenv("SCOUTRAG_LOG_PATH", str(tmp_path / "queries.jsonl"))
        monkeypatch.setenv("SCOUTRAG_DDG_URL", f"http://127.0.0.1:{port}/html/")

        # Case 1: HTTP 202 -> API returns 503 with 'Search unavailable', 1 request total (no retry).
        with TestClient(create_app(get_settings())) as client:
            resp = client.post("/ask", json={"question": "What port does ZephyrDB use?"})
            assert resp.status_code == 503
            detail = resp.json()["detail"]
            assert "search unavailable" in detail.lower()
            assert NOT_FOUND_ANSWER not in detail
            assert len(ddg_requests) == 1

            # CLI also surfaces 'Search unavailable' and exits 1.
            ddg_requests.clear()
            exit_code = cli_main(["ask", "What port does ZephyrDB use?"])
            captured = capsys.readouterr()
            assert exit_code == 1
            assert "search unavailable" in captured.err.lower()
            assert NOT_FOUND_ANSWER not in captured.err
            assert len(ddg_requests) == 1

            # Case 2: HTTP 200 containing challenge text -> stops on first request, returns 503.
            ddg_requests.clear()
            mode["response"] = "challenge_200"
            resp2 = client.post("/ask", json={"question": "What port does ZephyrDB use?"})
            assert resp2.status_code == 503
            assert "search unavailable" in resp2.json()["detail"].lower()
            assert len(ddg_requests) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_brave_search_opt_in_with_local_stub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opt-in Brave Search API runs when SCOUTRAG_SEARCH_API_KEY is set and never touches DDG."""
    brave_tokens_seen: list[str] = []

    class BraveAndDocStubHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/res/v1/web/search"):
                token = self.headers.get("X-Subscription-Token", "")
                brave_tokens_seen.append(token)
                if token != "valid-brave-key":
                    body = b'{"error": "unauthorized"}'
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                port = self.server.server_address[1]
                payload = json.dumps(
                    {
                        "web": {
                            "results": [
                                {"title": "NovaDB Docs", "url": f"http://127.0.0.1:{port}/novadb"}
                            ]
                        }
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if self.path == "/robots.txt":
                body = b"User-agent: *\nAllow: /\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/novadb":
                body = (
                    b"<html><head><title>NovaDB</title></head><body><main>"
                    b"<h1>NovaDB</h1><p>NovaDB listens on port 9182 by default and stores .nvec files.</p>"
                    b"</main></body></html>"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), BraveAndDocStubHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("SCOUTRAG_LLM", raising=False)
        monkeypatch.setenv("SCOUTRAG_DATA_DIR", str(tmp_path))
        monkeypatch.setenv("SCOUTRAG_DB_PATH", str(tmp_path / "scoutrag.db"))
        monkeypatch.setenv("SCOUTRAG_LOG_PATH", str(tmp_path / "queries.jsonl"))
        monkeypatch.setenv("SCOUTRAG_BRAVE_URL", f"http://127.0.0.1:{port}/res/v1/web/search")
        # Point DDG to an unreachable port to prove Brave path never touches DDG.
        monkeypatch.setenv("SCOUTRAG_DDG_URL", "http://127.0.0.1:9/html/")

        monkeypatch.setenv("SCOUTRAG_SEARCH_API_KEY", "valid-brave-key")
        with TestClient(create_app(get_settings())) as client:
            resp = client.post("/ask", json={"question": "What default port does NovaDB listen on?"})
            assert resp.status_code == 200, resp.text
            data = resp.json()
            assert data["route"] == "fetched"
            assert "9182" in data["answer"]
            assert len(data["citations"]) >= 1
            assert brave_tokens_seen and all(t == "valid-brave-key" for t in brave_tokens_seen)

        # Invalid Brave key -> 503 Search unavailable without leaking the secret token.
        monkeypatch.setenv("SCOUTRAG_SEARCH_API_KEY", "bad-secret-token")
        with TestClient(create_app(get_settings())) as client:
            client.delete("/index")
            err_resp = client.post("/ask", json={"question": "What default port does NovaDB listen on?"})
            assert err_resp.status_code == 503
            detail = err_resp.json()["detail"]
            assert "search unavailable" in detail.lower()
            assert "bad-secret-token" not in detail
    finally:
        server.shutdown()
        server.server_close()


def test_commoncrawl_backend_and_empty_domains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Local stub-server test for SCOUTRAG_SEARCH=commoncrawl: collinfo resolution,
    CDX JSON parsing + dedup, Playwright fetch + cited answer, and no-domain empty return."""
    cc_requests: list[str] = []

    class CCStubHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            port = self.server.server_address[1]
            if self.path == "/collinfo.json":
                cc_requests.append(self.path)
                body = json.dumps(
                    [
                        {
                            "id": "CC-MAIN-2026-47",
                            "cdx-api": f"http://127.0.0.1:{port}/CC-MAIN-2026-47-index",
                        }
                    ]
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path.startswith("/CC-MAIN-2026-47-index"):
                cc_requests.append(self.path)
                # Return NDJSON with duplicate URLs and a tracking param URL to test dedup.
                lines = [
                    json.dumps({"url": f"http://127.0.0.1:{port}/novadb/ports", "status": "200"}),
                    json.dumps({"url": f"http://127.0.0.1:{port}/novadb/ports", "status": "200"}),
                    json.dumps({"url": f"http://127.0.0.1:{port}/novadb/ports?ref=blog", "status": "200"}),
                    json.dumps({"url": f"http://127.0.0.1:{port}/novadb/storage", "status": "200"}),
                ]
                body = ("\n".join(lines) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/robots.txt":
                body = b"User-agent: *\nAllow: /\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/novadb/ports":
                body = (
                    b"<html><head><title>NovaDB Ports</title></head><body><main>"
                    b"<h1>NovaDB Network Ports</h1>"
                    b"<p>NovaDB listens on port 9182 for client queries and port 9183 for cluster heartbeats.</p>"
                    b"</main></body></html>"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/novadb/storage":
                body = (
                    b"<html><head><title>NovaDB Storage</title></head><body><main>"
                    b"<h1>NovaDB Storage</h1><p>NovaDB writes immutable segments to .nseg files.</p>"
                    b"</main></body></html>"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(404)
            self.end_headers()

    # Unit check CDX NDJSON parsing + dedup directly.
    parsed = parse_cc_cdx_lines(
        '\n{"url": "https://a.example/x#sec"}\n{"url": "https://a.example/x"}\n'
        '{"url": "https://a.example/y?ref=foo"}\nbad-json\n{"url": "https://a.example/z"}\n'
    )
    assert parsed == ["https://a.example/x", "https://a.example/z"]

    server = ThreadingHTTPServer(("127.0.0.1", 0), CCStubHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("SCOUTRAG_LLM", raising=False)
        monkeypatch.delenv("SCOUTRAG_SEARCH_API_KEY", raising=False)
        monkeypatch.setenv("SCOUTRAG_DATA_DIR", str(tmp_path))
        monkeypatch.setenv("SCOUTRAG_DB_PATH", str(tmp_path / "scoutrag.db"))
        monkeypatch.setenv("SCOUTRAG_LOG_PATH", str(tmp_path / "queries.jsonl"))
        monkeypatch.setenv("SCOUTRAG_SEARCH", "commoncrawl")
        monkeypatch.setenv("SCOUTRAG_CC_COLLINFO_URL", f"http://127.0.0.1:{port}/collinfo.json")
        # Unreachable DDG URL proves Common Crawl never falls back to DDG.
        monkeypatch.setenv("SCOUTRAG_DDG_URL", "http://127.0.0.1:9/html/")

        import asyncio

        # 1. No target_domains -> returns [] immediately, never hits DDG or CC index.
        no_dom_plan = ExplorationPlan(queries=["nova db ports"], target_domains=[], stop_if="done")
        assert asyncio.run(search_candidate_urls(no_dom_plan, get_settings())) == []
        assert cc_requests == []

        # 2. Target domain present -> resolves collinfo, queries <latest>-index, dedups, fetches, answers.
        dom_plan = ExplorationPlan(
            queries=["ports cluster"],
            target_domains=[f"127.0.0.1:{port}"],
            stop_if="done",
        )
        candidates = asyncio.run(search_candidate_urls(dom_plan, get_settings()))
        assert f"http://127.0.0.1:{port}/novadb/ports" in candidates
        assert f"http://127.0.0.1:{port}/novadb/storage" in candidates
        assert len(candidates) == len(set(candidates))
        assert any(r == "/collinfo.json" for r in cc_requests)
        assert any(r.startswith("/CC-MAIN-2026-47-index?") for r in cc_requests)

        with TestClient(create_app(get_settings())) as client:
            # Domain-named question via /ask -> CC stub -> Playwright -> cited answer.
            r_dom = client.post(
                "/ask",
                json={
                    "question": (
                        "According to novadb.org, what network ports does NovaDB listen on?"
                    )
                },
            )
            assert r_dom.status_code == 200, r_dom.text
            d_dom = r_dom.json()
            assert d_dom["route"] == "fetched"
            assert "9182" in d_dom["answer"]
            assert len(d_dom["citations"]) >= 1

            # Clear index, then ask a no-domain question -> clean not_found (never falls back to DDG 503).
            client.delete("/index")
            r_nodom = client.post("/ask", json={"question": "Who won the Global Widget Award in 2032?"})
            assert r_nodom.status_code == 200, r_nodom.text
            assert r_nodom.json()["route"] == "not_found"
            assert r_nodom.json()["answer"] == NOT_FOUND_ANSWER
            assert r_nodom.json()["citations"] == []

        # Unsupported SCOUTRAG_SEARCH value -> 503 Search unavailable.
        monkeypatch.setenv("SCOUTRAG_SEARCH", "nonexistent_backend")
        with TestClient(create_app(get_settings())) as bad_client:
            r_bad = bad_client.post("/ask", json={"question": "What port?"})
            assert r_bad.status_code == 503
            assert "search unavailable" in r_bad.json()["detail"].lower()
    finally:
        server.shutdown()
        server.server_close()
