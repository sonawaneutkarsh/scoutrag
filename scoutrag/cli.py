"""CLI entry point for ScoutRAG."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

import uvicorn

from scoutrag.indexer import VectorIndex
from scoutrag.llm import LLMConfigError, LLMRequestError
from scoutrag.pipeline import ScoutRAGAgent
from scoutrag.planner import SearchUnavailableError


async def _run_ask(question: str) -> dict:
    agent = ScoutRAGAgent()
    try:
        return await agent.ask(question)
    finally:
        await agent.close()


def _print_ask_result(result: dict) -> None:
    cov = result["coverage"]
    route_label = str(result["route"]).upper().replace("_", " ")
    print(f"\n[{route_label}]  hits={cov['hits']}  best_similarity={cov['best_similarity']:.4f}  latency={result['latency_ms']}ms")

    queries = result.get("queries") or []
    if queries:
        print("\nPlanner queries:")
        for q in queries:
            print(f"  - {q}")

    pages = result.get("fetched_pages") or []
    if pages:
        print(f"\nFetched pages ({len(pages)}):")
        for p in pages:
            print(f"  - [{p['status']}] {p['url']}")

    print("\nAnswer:")
    print(result["answer"])

    citations = result.get("citations") or []
    if citations:
        print("\nCitations:")
        for c in citations:
            print(f"  [{c['n']}] {c['url']}")
    print()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        prog="scoutrag",
        description="ScoutRAG — active-exploration RAG agent",
    )
    sub = parser.add_subparsers(dest="command")

    ask_p = sub.add_parser("ask", help="Ask a question (explores live web if index coverage is thin)")
    ask_p.add_argument("question", help="Question to answer")
    ask_p.add_argument("--json", action="store_true", help="Print full JSON response")

    idx_p = sub.add_parser("index", help="Inspect or clear the local vector index")
    idx_p.add_argument("--list", action="store_true", help="List indexed sources")
    idx_p.add_argument("--clear", action="store_true", help="Clear the index")
    idx_p.add_argument("--json", action="store_true", help="Print JSON output")

    serve_p = sub.add_parser("serve", help="Start the FastAPI server and web UI")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")

    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0

    if args.command == "ask":
        try:
            result = asyncio.run(_run_ask(args.question))
        except (LLMConfigError, LLMRequestError, SearchUnavailableError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            _print_ask_result(result)
        return 0

    if args.command == "index":
        idx = VectorIndex()
        if args.clear:
            counts = idx.clear()
            if args.json:
                print(json.dumps({"cleared": True, **counts}, indent=2))
            else:
                print(
                    f"Cleared index: {counts['deleted_sources']} sources, "
                    f"{counts['deleted_chunks']} chunks."
                )
            return 0

        # Default to --list if neither flag was given or --list was passed.
        data = idx.list_sources()
        if args.json:
            print(json.dumps(data, indent=2, ensure_ascii=False))
        else:
            print(
                f"Sources: {data['total_sources']}  |  "
                f"Chunks: {data['total_chunks']}  |  "
                f"Stale (>7d): {data['stale_count']}"
            )
            for s in data["sources"]:
                stale_tag = " [STALE]" if s["stale"] else ""
                print(
                    f"  - {s['url']}  chunks={s['chunk_count']}  "
                    f"status={s['status']}  fetched_at={s['fetched_at']}{stale_tag}"
                )
        return 0

    if args.command == "serve":
        uvicorn.run("scoutrag.api:app", host=args.host, port=args.port)
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
