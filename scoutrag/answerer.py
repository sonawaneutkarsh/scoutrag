"""Grounded answer synthesis and strict programmatic citation verification."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from scoutrag.config import Settings, get_settings
from scoutrag.indexer import RetrievedChunk, VectorIndex
from scoutrag.llm import LLMClient
from scoutrag.logging_utils import logger

NOT_FOUND_ANSWER = "I could not find that in the sources I fetched."

ANSWERER_SYSTEM_PROMPT = """You are ScoutRAG's strictly grounded RAG answerer.
Given numbered source excerpts [1]..[N] and a question, determine whether ANY excerpt directly states the answer.

Return a single JSON object with EXACTLY these keys:
{
  "found": true or false,
  "supporting_excerpt_number": integer 1..N or null,
  "answer": "Concise complete sentence answering the question using ONLY facts in the excerpts, with inline [n] citations (e.g. 'The default timeout is 5 seconds [2].'). Empty string if found is false."
}

Rules:
- Read ALL excerpts [1] through [N] carefully, including code snippets, function/class parameter defaults, and short notes.
- Set "found": true whenever ANY excerpt directly contains the answer.
- Set "found": false if the answer is NOT present in the excerpts (never guess or use outside memory).
- Every factual claim in "answer" MUST include an inline [n] citation matching the excerpt number.
- Do NOT write external citation URLs; cite only with [n]."""

_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_RAW_URL_RE = re.compile(r"https?://[^\s\)\]>\"']+")


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    citations: list[dict[str, object]]
    route: str  # "answered" | "not_found"


def _normalize_citation_groups(text: str) -> str:
    """Convert '[1, 2]' into '[1][2]' so every marker holds a single index."""

    def _repl(match: re.Match[str]) -> str:
        nums = [part.strip() for part in match.group(1).split(",") if part.strip().isdigit()]
        return "".join(f"[{n}]" for n in nums)

    return _CITATION_GROUP_RE.sub(_repl, text)


def _extract_json_dict(raw: str) -> dict[str, object] | None:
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


def verify_and_format_answer(
    raw_answer: str,
    chunks: list[RetrievedChunk],
    known_source_urls: set[str],
) -> AnswerResult:
    """Enforce exact refusal and programmatically verify all [n] citations against DB URLs."""
    text = raw_answer.strip()
    if not text:
        return AnswerResult(answer=NOT_FOUND_ANSWER, citations=[], route="not_found")

    text = re.sub(r"^(?:Answer|Response)\s*:\s*", "", text, flags=re.IGNORECASE).strip()

    normalized_refusal = text.lower().rstrip(".! ")
    if "i could not find that in the sources i fetched" in normalized_refusal:
        return AnswerResult(answer=NOT_FOUND_ANSWER, citations=[], route="not_found")

    # Reject invented raw URLs not present in the fetched index or verbatim inside retrieved chunks
    # (preserving example URLs like http://127.0.0.1:5000 quoted directly from fetched code snippets).
    chunk_corpus = "\n".join(c.content for c in chunks)
    for raw_url in _RAW_URL_RE.findall(text):
        cleaned_url = raw_url.rstrip(".,;:)")
        if cleaned_url not in known_source_urls and cleaned_url not in chunk_corpus:
            logger.warning("Stripping unverified raw URL emitted by LLM: %s", cleaned_url)
            text = text.replace(raw_url, "")

    text = _normalize_citation_groups(text)

    url_to_new_n: dict[str, int] = {}
    citations: list[dict[str, object]] = []

    def _rewrite_marker(match: re.Match[str]) -> str:
        raw_num = int(match.group(1))
        if 1 <= raw_num <= len(chunks):
            chunk = chunks[raw_num - 1]
            if chunk.url in known_source_urls:
                if chunk.url not in url_to_new_n:
                    new_n = len(citations) + 1
                    url_to_new_n[chunk.url] = new_n
                    citations.append({"n": new_n, "url": chunk.url})
                else:
                    new_n = url_to_new_n[chunk.url]
                return f"[{new_n}]"
        logger.warning("Stripping out-of-range or unindexed citation [%d]", raw_num)
        return ""

    verified_text = re.sub(r"\[(\d+)\]", _rewrite_marker, text)
    verified_text = re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", verified_text)
    verified_text = re.sub(r"[ \t]+([.,;:])", r"\1", verified_text)
    verified_text = re.sub(r" {2,}", " ", verified_text).strip()

    # Invariant: never return factual prose with zero verified citations.
    if not citations or not verified_text:
        return AnswerResult(answer=NOT_FOUND_ANSWER, citations=[], route="not_found")

    return AnswerResult(
        answer=verified_text,
        citations=citations,
        route="answered",
    )


async def synthesize_answer(
    question: str,
    index: VectorIndex,
    llm: LLMClient,
    settings: Settings | None = None,
) -> AnswerResult:
    """Retrieve top-5 non-stale chunks, run 1 grounded LLM call, and verify citations."""
    cfg = settings or get_settings()
    chunks = index.search(question, top_k=cfg.answer_top_k, hybrid_rerank=True)
    if not chunks:
        return AnswerResult(answer=NOT_FOUND_ANSWER, citations=[], route="not_found")

    excerpts: list[str] = []
    for i, ch in enumerate(chunks, start=1):
        title_part = f" | Title: {ch.title}" if ch.title else ""
        excerpts.append(f"[{i}] URL: {ch.url}{title_part}\n{ch.content}")
    context_block = "\n\n---\n\n".join(excerpts)

    user_prompt = (
        f"Excerpts:\n{context_block}\n\n"
        f"Question: {question}"
    )

    raw = await llm.chat(
        ANSWERER_SYSTEM_PROMPT,
        user_prompt,
        json_mode=True,
        temperature=0.0,
    )
    known_urls = index.get_source_urls()

    parsed = _extract_json_dict(raw)
    if parsed is not None:
        if not parsed.get("found"):
            return AnswerResult(answer=NOT_FOUND_ANSWER, citations=[], route="not_found")
        ans_text = str(parsed.get("answer") or "").strip()
        if not ans_text:
            return AnswerResult(answer=NOT_FOUND_ANSWER, citations=[], route="not_found")
        supp = parsed.get("supporting_excerpt_number")
        if (
            not re.search(r"\[\d+(?:\s*,\s*\d+)*\]", ans_text)
            and isinstance(supp, int)
            and not isinstance(supp, bool)
            and 1 <= supp <= len(chunks)
        ):
            ans_text = f"{ans_text} [{supp}]"
        return verify_and_format_answer(ans_text, chunks, known_urls)

    return verify_and_format_answer(raw, chunks, known_urls)
