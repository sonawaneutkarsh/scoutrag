"""Local chunking, CPU embedding, and sqlite-vec storage for ScoutRAG.

Architectural trade-offs:
1. Local embeddings (`all-MiniLM-L6-v2` on CPU) over an embedding API: zero API keys,
   zero network latency per chunk, and deterministic offline/local behavior.
2. `sqlite-vec` over a standalone vector database server: single-file embedded store
   alongside chunk text and fetch timestamps, inspectable with standard SQLite tooling.
3. ~256-token chunks with 50-token overlap (instead of ~500 tokens): MiniLM silently
   truncates inputs past 256 wordpiece tokens, so sizing chunks to ~250 tokens keeps
   the entire chunk represented in its vector while top-5 retrieval still supplies
   ~1,250 tokens of synthesis context.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sqlite_vec
from sentence_transformers import SentenceTransformer

from scoutrag.config import Settings, get_settings

EMBEDDING_DIM = 384

_MODEL_LOCK = threading.Lock()
_MODELS: dict[str, SentenceTransformer] = {}
_CHUNK_TOKENIZERS: dict[str, Any] = {}


def _get_embedder(model_name: str) -> SentenceTransformer:
    with _MODEL_LOCK:
        model = _MODELS.get(model_name)
        if model is None:
            model = SentenceTransformer(model_name, device="cpu")
            _MODELS[model_name] = model
        return model


def _get_chunk_tokenizer(model_name: str) -> Any | None:
    """Return an isolated fast Tokenizer with truncation disabled so full docs chunk cleanly."""
    with _MODEL_LOCK:
        tok = _CHUNK_TOKENIZERS.get(model_name)
        if tok is not None:
            return tok
    embedder = _get_embedder(model_name)
    fast_tok = getattr(embedder.tokenizer, "_tokenizer", None)
    if fast_tok is None or not hasattr(fast_tok, "to_str"):
        return None
    from tokenizers import Tokenizer

    isolated = Tokenizer.from_str(fast_tok.to_str())
    isolated.no_truncation()
    if hasattr(isolated, "no_padding"):
        isolated.no_padding()
    with _MODEL_LOCK:
        _CHUNK_TOKENIZERS[model_name] = isolated
    return isolated


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _to_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _normalize_for_hash(text: str) -> str:
    return " ".join(text.split())


def _rerank_score(chunk_content: str, chunk_url: str, sim: float, query: str) -> float:
    tokens = [
        tok for tok in re.findall(r"[a-z0-9_]+", query.lower())
        if len(tok) >= 3 and tok not in {"the", "and", "for", "with", "what", "which", "does", "according", "are", "how", "from", "into"}
    ]
    if not tokens:
        return sim
    haystack = (chunk_content + " " + chunk_url).lower()
    hits = sum(1 for t in set(tokens) if t in haystack)
    return sim + 0.10 * (hits / len(set(tokens)))


def compute_chunk_hash(text: str) -> str:
    return hashlib.sha256(_normalize_for_hash(text).encode("utf-8")).hexdigest()


def chunk_text(
    text: str,
    *,
    model_name: str = "all-MiniLM-L6-v2",
    chunk_size_tokens: int = 256,
    overlap_tokens: int = 50,
) -> list[str]:
    """Split text into ~256-token chunks with 50-token overlap while preserving casing.

    Uses the MiniLM tokenizer's character offset mapping so chunk boundaries stay
    aligned with the embedder's actual wordpiece budget without lowercasing or mangling
    code/URLs via decode().
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    # Leave room for [CLS] and [SEP] added during MiniLM encoding.
    max_tokens = max(32, chunk_size_tokens - 6)
    overlap = min(overlap_tokens, max_tokens // 2)
    step = max(1, max_tokens - overlap)

    chunk_tok = _get_chunk_tokenizer(model_name)
    if chunk_tok is not None:
        encoding = chunk_tok.encode(cleaned, add_special_tokens=False)
        offsets: list[tuple[int, int]] = [
            (start, end) for (start, end) in encoding.offsets if end > start
        ]
    else:
        offsets = []

    if not offsets:
        # Whitespace fallback if fast tokenizer offsets are unavailable.
        words = cleaned.split()
        if len(words) <= max_tokens:
            return [cleaned]
        chunks: list[str] = []
        for i in range(0, len(words), step):
            piece = " ".join(words[i : i + max_tokens]).strip()
            if piece:
                chunks.append(piece)
            if i + max_tokens >= len(words):
                break
        return chunks

    total_tokens = len(offsets)
    if total_tokens <= max_tokens:
        return [cleaned]

    chunks = []
    n_chars = len(cleaned)
    for start_tok in range(0, total_tokens, step):
        end_tok = min(total_tokens, start_tok + max_tokens)
        char_start = offsets[start_tok][0]
        char_end = offsets[end_tok - 1][1]

        # Snap to nearest word boundary so wordpieces aren't sliced mid-word.
        while char_start > 0 and not cleaned[char_start - 1].isspace() and not cleaned[char_start].isspace():
            char_start -= 1
        while char_end < n_chars and not cleaned[char_end].isspace() and not cleaned[char_end - 1].isspace():
            char_end += 1

        piece = cleaned[char_start:char_end].strip()
        if piece:
            chunks.append(piece)
        if end_tok >= total_tokens:
            break

    return chunks


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int
    url: str
    title: str
    chunk_index: int
    content: str
    fetched_at: str
    similarity: float


class VectorIndex:
    """SQLite + sqlite-vec local index with URL+hash dedup and 7-day staleness filtering."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.db_path: Path = self.settings.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                f"""
                CREATE TABLE IF NOT EXISTS sources (
                    url TEXT PRIMARY KEY,
                    status INTEGER NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    fetched_at TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT NOT NULL,
                    chunk_hash TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    fetched_at TEXT NOT NULL,
                    UNIQUE(url, chunk_hash)
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_url ON chunks(url);
                CREATE INDEX IF NOT EXISTS idx_chunks_fetched_at ON chunks(fetched_at);
                CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
                    chunk_id INTEGER PRIMARY KEY,
                    embedding float[{EMBEDDING_DIM}] distance_metric=cosine
                );
                """
            )

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        model = _get_embedder(self.settings.embed_model)
        vecs = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]

    def index_page(
        self,
        *,
        url: str,
        status: int,
        title: str,
        text: str,
        fetched_at: datetime | None = None,
    ) -> dict[str, int]:
        """Chunk, deduplicate by (url, chunk_hash), embed new chunks, and upsert into sqlite-vec."""
        ts = _to_iso(fetched_at or _utc_now())
        raw_chunks = chunk_text(
            text,
            model_name=self.settings.embed_model,
            chunk_size_tokens=self.settings.chunk_size_tokens,
            overlap_tokens=self.settings.chunk_overlap_tokens,
        )

        # Deduplicate identical chunks within the same document while preserving order.
        unique_chunks: list[tuple[int, str, str]] = []
        seen_hashes: set[str] = set()
        for idx, piece in enumerate(raw_chunks):
            chash = compute_chunk_hash(piece)
            if chash in seen_hashes:
                continue
            seen_hashes.add(chash)
            unique_chunks.append((len(unique_chunks), chash, piece))

        with self._lock, self._connect() as conn:
            existing_rows = conn.execute(
                "SELECT id, chunk_hash FROM chunks WHERE url = ?",
                (url,),
            ).fetchall()
            existing_by_hash = {row["chunk_hash"]: int(row["id"]) for row in existing_rows}

            new_hashes = {chash for (_, chash, _) in unique_chunks}
            obsolete_ids = [
                cid for chash, cid in existing_by_hash.items() if chash not in new_hashes
            ]
            for cid in obsolete_ids:
                conn.execute("DELETE FROM vec_chunks WHERE chunk_id = ?", (cid,))
                conn.execute("DELETE FROM chunks WHERE id = ?", (cid,))

            to_insert: list[tuple[int, str, str]] = []
            reused = 0
            for chunk_index, chash, piece in unique_chunks:
                existing_id = existing_by_hash.get(chash)
                if existing_id is not None:
                    conn.execute(
                        "UPDATE chunks SET fetched_at = ?, chunk_index = ? WHERE id = ?",
                        (ts, chunk_index, existing_id),
                    )
                    reused += 1
                else:
                    to_insert.append((chunk_index, chash, piece))

            added = 0
            if to_insert:
                embeddings = self.embed_texts([piece for (_, _, piece) in to_insert])
                for (chunk_index, chash, piece), vec in zip(to_insert, embeddings):
                    cur = conn.execute(
                        """
                        INSERT INTO chunks (url, chunk_hash, chunk_index, content, fetched_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (url, chash, chunk_index, piece, ts),
                    )
                    chunk_id = int(cur.lastrowid)
                    conn.execute(
                        "INSERT INTO vec_chunks (chunk_id, embedding) VALUES (?, ?)",
                        (chunk_id, sqlite_vec.serialize_float32(vec.tolist())),
                    )
                    added += 1

            conn.execute(
                """
                INSERT INTO sources (url, status, title, fetched_at, chunk_count)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    status = excluded.status,
                    title = excluded.title,
                    fetched_at = excluded.fetched_at,
                    chunk_count = excluded.chunk_count
                """,
                (url, int(status), title or "", ts, len(unique_chunks)),
            )
            conn.commit()

        return {
            "chunks_added": added,
            "chunks_reused": reused,
            "chunks_removed": len(obsolete_ids),
            "total_chunks": len(unique_chunks),
        }

    def search(
        self,
        query: str | np.ndarray,
        *,
        top_k: int = 5,
        now: datetime | None = None,
        hybrid_rerank: bool = False,
    ) -> list[RetrievedChunk]:
        """Return up to top_k non-stale chunks ordered by descending cosine similarity."""
        if top_k <= 0:
            return []

        q_vec = self.embed_query(query) if isinstance(query, str) else np.asarray(query, dtype=np.float32)
        ref_now = now or _utc_now()
        cutoff_dt = ref_now - timedelta(days=self.settings.stale_after_days)

        with self._lock, self._connect() as conn:
            total_vec = int(conn.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0])
            if total_vec == 0:
                return []

            # Over-fetch KNN candidates first and filter stale chunks in SQL/Python so stale
            # rows never displace fresh matches out of top_k.
            target_pool = max(top_k * 4, 20) if (hybrid_rerank and isinstance(query, str)) else top_k
            k_limit = min(total_vec, max(target_pool * 4, 50))
            while True:
                rows = conn.execute(
                    """
                    SELECT c.id, c.url, c.chunk_index, c.content, c.fetched_at,
                           COALESCE(s.title, '') AS title, v.distance
                    FROM vec_chunks v
                    JOIN chunks c ON c.id = v.chunk_id
                    LEFT JOIN sources s ON s.url = c.url
                    WHERE v.embedding MATCH ? AND k = ?
                    ORDER BY v.distance ASC
                    """,
                    (sqlite_vec.serialize_float32(q_vec.tolist()), k_limit),
                ).fetchall()

                fresh: list[RetrievedChunk] = []
                for row in rows:
                    if _parse_iso(row["fetched_at"]) < cutoff_dt:
                        continue
                    sim = max(0.0, min(1.0, 1.0 - float(row["distance"])))
                    fresh.append(
                        RetrievedChunk(
                            chunk_id=int(row["id"]),
                            url=str(row["url"]),
                            title=str(row["title"]),
                            chunk_index=int(row["chunk_index"]),
                            content=str(row["content"]),
                            fetched_at=str(row["fetched_at"]),
                            similarity=sim,
                        )
                    )
                    if len(fresh) >= target_pool:
                        break

                if len(fresh) >= target_pool or k_limit >= total_vec:
                    if hybrid_rerank and isinstance(query, str) and fresh:
                        fresh.sort(
                            key=lambda c: _rerank_score(c.content, c.url, c.similarity, query),
                            reverse=True,
                        )
                    return fresh[:top_k]
                k_limit = min(total_vec, k_limit * 2)

    def has_source(self, url: str) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT 1 FROM sources WHERE url = ?", (url,)).fetchone()
            return row is not None

    def get_source_urls(self) -> set[str]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT url FROM sources").fetchall()
            return {str(r["url"]) for r in rows}

    def list_sources(self, *, now: datetime | None = None) -> dict[str, Any]:
        ref_now = now or _utc_now()
        cutoff_dt = ref_now - timedelta(days=self.settings.stale_after_days)

        with self._lock, self._connect() as conn:
            src_rows = conn.execute(
                "SELECT url, status, title, fetched_at, chunk_count FROM sources ORDER BY fetched_at DESC"
            ).fetchall()
            chunk_rows = conn.execute("SELECT url, fetched_at FROM chunks").fetchall()

        stale_by_url: dict[str, int] = {}
        total_chunks = 0
        stale_chunks_total = 0
        for r in chunk_rows:
            total_chunks += 1
            if _parse_iso(r["fetched_at"]) < cutoff_dt:
                stale_chunks_total += 1
                u = str(r["url"])
                stale_by_url[u] = stale_by_url.get(u, 0) + 1

        sources: list[dict[str, Any]] = []
        for s in src_rows:
            u = str(s["url"])
            src_stale = _parse_iso(s["fetched_at"]) < cutoff_dt or stale_by_url.get(u, 0) > 0
            sources.append(
                {
                    "url": u,
                    "status": int(s["status"]),
                    "title": str(s["title"]),
                    "chunk_count": int(s["chunk_count"]),
                    "fetched_at": str(s["fetched_at"]),
                    "stale": src_stale,
                    "stale_chunks": stale_by_url.get(u, 0),
                }
            )

        return {
            "sources": sources,
            "total_sources": len(sources),
            "total_chunks": total_chunks,
            "stale_count": stale_chunks_total,
        }

    def clear(self) -> dict[str, int]:
        with self._lock, self._connect() as conn:
            deleted_sources = int(conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0])
            deleted_chunks = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            conn.execute("DELETE FROM vec_chunks")
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM sources")
            conn.commit()
        return {
            "deleted_sources": deleted_sources,
            "deleted_chunks": deleted_chunks,
        }
