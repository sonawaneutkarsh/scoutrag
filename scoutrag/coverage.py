"""Inspectable coverage gate for ScoutRAG.

Before answering or searching, ScoutRAG checks what its local index actually covers
using two explicit metrics:
1. `hits`: number of non-stale retrieved chunks >= hit_similarity_threshold (0.35)
2. `best_similarity`: peak cosine similarity among non-stale retrieved chunks (>= 0.45)

If hits >= 3 and best_similarity >= 0.45 -> verdict INDEX (answer from index).
Otherwise -> verdict EXPLORE (trigger live web exploration).
"""

from __future__ import annotations

from dataclasses import dataclass

from scoutrag.config import Settings, get_settings
from scoutrag.indexer import RetrievedChunk, VectorIndex
from scoutrag.logging_utils import logger


@dataclass(frozen=True)
class CoverageResult:
    verdict: str  # "INDEX" | "EXPLORE"
    hits: int
    best_similarity: float
    chunks: list[RetrievedChunk]

    def to_dict(self) -> dict[str, float | int]:
        return {
            "hits": self.hits,
            "best_similarity": round(self.best_similarity, 4),
        }

    def thin_summary(self, max_items: int = 3) -> str:
        if not self.chunks:
            return "Index is empty (0 non-stale chunks)."
        lines = [
            f"Retrieved {len(self.chunks)} chunks; hits>={0.35:.2f}: {self.hits}; "
            f"best_similarity={self.best_similarity:.3f}."
        ]
        for ch in self.chunks[:max_items]:
            snippet = " ".join(ch.content.split())[:140]
            lines.append(f"- ({ch.similarity:.3f}) {ch.url} :: {snippet}")
        return "\n".join(lines)


def evaluate_coverage(
    question: str,
    index: VectorIndex,
    settings: Settings | None = None,
) -> CoverageResult:
    """Compute and log the inspectable coverage verdict for a question."""
    cfg = settings or get_settings()
    chunks = index.search(question, top_k=cfg.coverage_top_k)

    best_similarity = max((c.similarity for c in chunks), default=0.0)
    hits = sum(1 for c in chunks if c.similarity >= cfg.hit_similarity_threshold)

    verdict = (
        "INDEX"
        if (hits >= cfg.min_hits and best_similarity >= cfg.best_similarity_threshold)
        else "EXPLORE"
    )

    logger.info(
        "coverage verdict=%s hits=%d best_similarity=%.4f "
        "(thresholds: min_hits=%d hit_sim>=%.2f best_sim>=%.2f)",
        verdict,
        hits,
        best_similarity,
        cfg.min_hits,
        cfg.hit_similarity_threshold,
        cfg.best_similarity_threshold,
    )

    return CoverageResult(
        verdict=verdict,
        hits=hits,
        best_similarity=best_similarity,
        chunks=chunks,
    )
