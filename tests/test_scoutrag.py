"""The 6 ScoutRAG acceptance tests (all run against real local Ollama qwen2.5:7b)."""

from __future__ import annotations

import asyncio
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scoutrag.answerer import NOT_FOUND_ANSWER
from scoutrag.api import create_app
from scoutrag.config import get_settings
from scoutrag.fetcher import WebFetcher
from scoutrag.llm import GeminiClient, LLMConfigError, OllamaClient, get_llm_client

BENCHMARK_PATH = Path(__file__).resolve().parent.parent / "benchmark" / "questions.json"


def _load_benchmark() -> dict:
    return json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))


def _score_answer(answer: str, item: dict) -> bool:
    if answer.strip() == NOT_FOUND_ANSWER:
        return False
    lower = answer.lower()
    for term in item.get("expected_all", []):
        if term.lower() not in lower:
            return False
    any_terms = item.get("expected_any", [])
    if any_terms and not any(term.lower() in lower for term in any_terms):
        return False
    return True


def _make_isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("SCOUTRAG_LLM", raising=False)
    monkeypatch.setenv("SCOUTRAG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SCOUTRAG_DB_PATH", str(tmp_path / "scoutrag.db"))
    monkeypatch.setenv("SCOUTRAG_LOG_PATH", str(tmp_path / "queries.jsonl"))
    return TestClient(create_app(get_settings()))


def test_1_empty_index_qa(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Acceptance Test 1: 10-question empty-index QA >= 8/10 correct with verified citations."""
    data = _load_benchmark()
    questions = data["questions"]
    assert len(questions) == 10

    with _make_isolated_client(tmp_path, monkeypatch) as client:
        del_resp = client.delete("/index")
        assert del_resp.status_code == 200

        fetched_during_run: set[str] = set()
        correct_count = 0

        for item in questions:
            resp = client.post("/ask", json={"question": item["question"]})
            assert resp.status_code == 200, resp.text
            payload = resp.json()

            for page in payload["fetched_pages"]:
                fetched_during_run.add(page["url"])

            passed = _score_answer(payload["answer"], item)
            cites = payload["citations"]
            cited_urls = {c["url"] for c in cites}

            print(
                f"\n[Q:{item['id']}] route={payload['route']} passed={passed} "
                f"fetched={len(payload['fetched_pages'])} cites={len(cites)} "
                f"latency={payload['latency_ms']}ms\n  answer={payload['answer']}"
            )

            if passed:
                assert len(cites) >= 1, f"Correct answer for {item['id']} lacked citations"
                assert cited_urls.issubset(fetched_during_run), (
                    f"Citation URL(s) {cited_urls - fetched_during_run} were not fetched during run"
                )
                correct_count += 1

        print(f"\n[Benchmark Summary] Score: {correct_count}/10")
        assert correct_count >= 8, f"Expected >= 8/10 correct, got {correct_count}/10"


def test_2_no_fabrication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Acceptance Test 2: 3 unanswerable questions return exact refusal with zero citations."""
    unanswerable = _load_benchmark()["unanswerable"]
    assert len(unanswerable) == 3

    with _make_isolated_client(tmp_path, monkeypatch) as client:
        client.delete("/index")
        for item in unanswerable:
            resp = client.post("/ask", json={"question": item["question"]})
            assert resp.status_code == 200, resp.text
            payload = resp.json()
            assert payload["answer"] == NOT_FOUND_ANSWER
            assert payload["citations"] == []
            assert payload["route"] == "not_found"
            assert not re.search(r"https?://", payload["answer"], flags=re.IGNORECASE)


def test_3_bounded_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Acceptance Test 3: single question fetches <= 8 pages and finishes < 120s."""
    with _make_isolated_client(tmp_path, monkeypatch) as client:
        client.delete("/index")
        resp = client.post(
            "/ask",
            json={
                "question": (
                    "According to the installation page on flask.palletsprojects.com, "
                    "which dependencies are installed automatically with Flask?"
                )
            },
        )
        assert resp.status_code == 200, resp.text
        payload = resp.json()
        fetched_count = len(payload["fetched_pages"])
        latency_ms = payload["latency_ms"]
        print(f"\n[Bounded Fetch] fetched_pages={fetched_count} (max 8), latency_ms={latency_ms} (<120000)")
        assert fetched_count >= 1, "Expected live exploration to fetch at least 1 page"
        assert fetched_count <= 8
        assert latency_ms < 120_000


def test_4_index_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Acceptance Test 4: related second question reuses index with 0 new fetches (route=index)."""
    with _make_isolated_client(tmp_path, monkeypatch) as client:
        client.delete("/index")

        first = client.post(
            "/ask",
            json={
                "question": (
                    "According to the installation page on flask.palletsprojects.com, "
                    "what minimum Python version does Flask support and which dependencies are installed automatically?"
                )
            },
        )
        assert first.status_code == 200, first.text
        first_data = first.json()
        assert first_data["route"] == "fetched"
        assert len(first_data["fetched_pages"]) >= 1
        assert len(first_data["citations"]) >= 1

        idx_before = client.get("/index").json()

        second = client.post(
            "/ask",
            json={
                "question": (
                    "On flask.palletsprojects.com installation docs, which automatically installed dependency "
                    "signs Flask's session cookie and which dependency renders templates?"
                )
            },
        )
        assert second.status_code == 200, second.text
        second_data = second.json()
        print(
            f"\n[Index Reuse] route={second_data['route']} "
            f"coverage={second_data['coverage']} fetched={len(second_data['fetched_pages'])}"
        )
        assert second_data["route"] == "index"
        assert second_data["fetched_pages"] == []
        assert second_data["coverage"]["hits"] >= 3
        assert second_data["coverage"]["best_similarity"] >= 0.45
        assert len(second_data["citations"]) >= 1
        assert "itsdangerous" in second_data["answer"].lower() or "jinja" in second_data["answer"].lower()

        idx_after = client.get("/index").json()
        assert idx_after["total_chunks"] == idx_before["total_chunks"]


def test_5_politeness_robots_and_429(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Acceptance Test 5: robots.txt /private/ is never fetched; HTTP 429 stops host requests."""
    requested_paths: list[str] = []
    req_lock = threading.Lock()

    class PolitenessHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            with req_lock:
                requested_paths.append(self.path)

            if self.path == "/robots.txt":
                body = b"User-agent: *\nDisallow: /private/\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path.startswith("/rate-"):
                body = b"Too Many Requests"
                self.send_response(429)
                self.send_header("Retry-After", "1")
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/allowed/doc":
                body = (
                    b"<html><head><title>Allowed Doc</title></head><body><main>"
                    b"<h1>Allowed Doc</h1><p>ScoutRAG verifies politeness rules cleanly.</p>"
                    b"</main></body></html>"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/private/secret":
                body = b"<html><body><main>TOP SECRET PRIVATE DATA</main></body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), PolitenessHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        monkeypatch.setenv("SCOUTRAG_DATA_DIR", str(tmp_path))
        fetcher = WebFetcher(get_settings())

        async def _run_checks():
            try:
                base = f"http://127.0.0.1:{port}"
                pages_a = await fetcher.fetch_urls([f"{base}/allowed/doc", f"{base}/private/secret"])
                assert [p.url for p in pages_a] == [f"{base}/allowed/doc"]
                assert pages_a[0].status == 200
                assert "/private/secret" not in requested_paths

                requested_paths.clear()
                pages_b = await fetcher.fetch_urls(
                    [f"{base}/rate-1", f"{base}/rate-2", f"{base}/rate-3"]
                )
                assert [p.url for p in pages_b] == [f"{base}/rate-1"]
                assert pages_b[0].status == 429
                assert "/rate-1" in requested_paths
                assert "/rate-2" not in requested_paths
                assert "/rate-3" not in requested_paths
            finally:
                await fetcher.close()

        asyncio.run(_run_checks())
    finally:
        server.shutdown()
        server.server_close()


def test_6_local_only_default_and_gemini_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Acceptance Test 6: local-only default works with no API key; Gemini opt-in & fail-loudly checks."""
    # 1. Unset SCOUTRAG_LLM + GEMINI_API_KEY -> Ollama default works end-to-end.
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("SCOUTRAG_LLM", raising=False)
    client_default = get_llm_client(get_settings())
    assert isinstance(client_default, OllamaClient)
    assert client_default.model_name == "qwen2.5:7b"

    # 2. GEMINI_API_KEY present in env WITHOUT SCOUTRAG_LLM=gemini -> STILL Ollama!
    monkeypatch.setenv("GEMINI_API_KEY", "should-be-ignored-without-opt-in")
    monkeypatch.delenv("SCOUTRAG_LLM", raising=False)
    client_ignored = get_llm_client(get_settings())
    assert isinstance(client_ignored, OllamaClient)

    # 3. SCOUTRAG_LLM=gemini WITHOUT GEMINI_API_KEY -> clear error, no silent fallback!
    monkeypatch.setenv("SCOUTRAG_LLM", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
        get_llm_client(get_settings())

    with TestClient(create_app(get_settings())) as api_client:
        err_resp = api_client.post("/ask", json={"question": "Hello?"})
        assert err_resp.status_code == 400
        assert "GEMINI_API_KEY" in err_resp.json()["detail"]

    # 4. SCOUTRAG_LLM=gemini WITH GEMINI_API_KEY -> GeminiClient selected.
    monkeypatch.setenv("SCOUTRAG_LLM", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-opt-in-key")
    client_gemini = get_llm_client(get_settings())
    assert isinstance(client_gemini, GeminiClient)

    # 5. Full local-only ask -> fetch -> cited answer flow with zero LLM API keys set.
    with _make_isolated_client(tmp_path, monkeypatch) as client:
        client.delete("/index")
        resp = client.post(
            "/ask",
            json={
                "question": (
                    "According to the sandbox docs on jinja.palletsprojects.com, "
                    "which class creates a sandboxed Jinja environment?"
                )
            },
        )
        assert resp.status_code == 200, resp.text
        payload = resp.json()
        assert payload["route"] == "fetched"
        assert len(payload["fetched_pages"]) >= 1
        assert len(payload["citations"]) >= 1
        assert "SandboxedEnvironment" in payload["answer"]
