"""Offline index builder: parsed JSONL -> SQLite + NumPy vectors (with cache) + BM25."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Callable, Sequence

import numpy as np

from finqa.config import AppSettings
from finqa.index.bm25_index import BM25Index
from finqa.index.embedder import EmbeddingClient, create_embedder
from finqa.index.store import IndexStore
from finqa.ingest.chunker import load_chunks_jsonl
from finqa.models import ChunkType, DocumentChunk


@dataclass(frozen=True)
class BuildReport:
    total_chunks: int
    table_chunks: int
    dimensions: int
    cached_hits: int
    newly_embedded: int
    embedding_tokens: int
    embedding_model: str
    query_embedding_model: str
    index_dir: Path


class EmbeddingCache:
    """SQLite cache storing computed embeddings keyed by (chunk_id, model) to avoid re-billing."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.cache_path)) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS embed_cache (
                        chunk_id TEXT NOT NULL,
                        model TEXT NOT NULL,
                        dim INTEGER NOT NULL,
                        vec BLOB NOT NULL,
                        PRIMARY KEY (chunk_id, model)
                    )
                    """
                )

    def get_many(self, chunk_ids: Sequence[str], model: str) -> dict[str, np.ndarray]:
        if not chunk_ids:
            return {}
        found: dict[str, np.ndarray] = {}
        with closing(sqlite3.connect(self.cache_path)) as conn:
            # Query in slices to stay well under SQLite variable limits.
            for i in range(0, len(chunk_ids), 500):
                batch = chunk_ids[i : i + 500]
                placeholders = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"SELECT chunk_id, dim, vec FROM embed_cache WHERE model = ? AND chunk_id IN ({placeholders})",
                    [model, *batch],
                ).fetchall()
                for cid, dim, blob in rows:
                    found[str(cid)] = np.frombuffer(blob, dtype=np.float32).copy().reshape(int(dim))
        return found

    def put_many(self, chunk_ids: Sequence[str], model: str, vectors: np.ndarray) -> None:
        if len(chunk_ids) == 0:
            return
        dim = int(vectors.shape[1])
        rows = [
            (cid, model, dim, np.asarray(vectors[i], dtype=np.float32).tobytes())
            for i, cid in enumerate(chunk_ids)
        ]
        with closing(sqlite3.connect(self.cache_path)) as conn:
            with conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO embed_cache (chunk_id, model, dim, vec) VALUES (?, ?, ?, ?)",
                    rows,
                )


def load_all_parsed_chunks(
    parsed_dir: Path,
    *,
    companies: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[DocumentChunk]:
    """Load DocumentChunk items from all JSONL files in parsed_dir."""
    chunks: list[DocumentChunk] = []
    allowed = set(companies) if companies else None
    for jsonl_path in sorted(parsed_dir.glob("*.jsonl")):
        file_chunks = load_chunks_jsonl(jsonl_path)
        if allowed is not None:
            file_chunks = [c for c in file_chunks if c.company in allowed or c.stock_code in allowed]
        chunks.extend(file_chunks)
    if limit is not None and limit > 0:
        return chunks[:limit]
    return chunks


def build_hybrid_index(
    chunks: Sequence[DocumentChunk],
    index_dir: Path,
    embedder: EmbeddingClient,
    *,
    use_cache: bool = True,
    on_progress: Callable[[str], None] | None = None,
    existing_task_ids: dict[int, str] | None = None,
) -> BuildReport:
    """Build and persist SQLite + NumPy vector index + jieba BM25 index."""
    if not chunks:
        raise ValueError("Cannot build index from empty chunk list")

    index_dir.mkdir(parents=True, exist_ok=True)
    model_name = embedder.document_model
    cache = EmbeddingCache(index_dir / "embed_cache.db") if use_cache else None

    chunk_ids = [c.chunk_id for c in chunks]
    cached_map = cache.get_many(chunk_ids, model_name) if cache else {}
    missing_indices = [i for i, cid in enumerate(chunk_ids) if cid not in cached_map]

    newly_embedded_tokens = 0
    if missing_indices:
        missing_texts = [chunks[i].embedding_text() for i in missing_indices]
        missing_chunk_ids = [chunk_ids[i] for i in missing_indices]
        if on_progress:
            on_progress(
                f"Embedding {len(missing_texts)} chunks with {model_name} "
                f"(cached hits: {len(cached_map)})..."
            )

        def _persist_batch(batch_offset: int, batch_vecs: np.ndarray) -> None:
            if cache is not None:
                batch_ids = missing_chunk_ids[batch_offset : batch_offset + len(batch_vecs)]
                cache.put_many(batch_ids, model_name, batch_vecs)

        try:
            kwargs: dict = {"on_progress": on_progress, "on_batch_done": _persist_batch}
            if existing_task_ids:
                kwargs["existing_task_ids"] = existing_task_ids
            new_vecs, newly_embedded_tokens = embedder.embed_documents(
                missing_texts,
                **kwargs,
            )
        except TypeError:
            # Backward-compatible for simple custom/test embedders without on_batch_done.
            new_vecs, newly_embedded_tokens = embedder.embed_documents(
                missing_texts,
                on_progress=on_progress,
            )
            if cache is not None:
                cache.put_many(missing_chunk_ids, model_name, new_vecs)
        for pos, orig_idx in enumerate(missing_indices):
            cached_map[chunk_ids[orig_idx]] = new_vecs[pos]

    matrix = np.vstack([cached_map[cid] for cid in chunk_ids]).astype(np.float32)

    if on_progress:
        on_progress(f"Building jieba BM25 index for {len(chunks)} chunks...")
    bm25 = BM25Index.from_chunks(chunks)
    bm25.save(index_dir / "bm25.pkl")

    store = IndexStore(index_dir)
    meta = {
        "embedding_model": embedder.document_model,
        "query_embedding_model": embedder.query_model,
        "embedding_tokens": newly_embedded_tokens,
        "built_at": datetime.now(timezone.utc).isoformat(),
    }
    store.save(chunks, matrix, meta=meta)
    try:
        from finqa.index.metrics import build_metrics_table

        build_metrics_table(store.db_path)
    except Exception:
        pass

    table_chunks = sum(1 for c in chunks if c.chunk_type == ChunkType.TABLE)
    return BuildReport(
        total_chunks=len(chunks),
        table_chunks=table_chunks,
        dimensions=int(matrix.shape[1]),
        cached_hits=len(chunks) - len(missing_indices),
        newly_embedded=len(missing_indices),
        embedding_tokens=newly_embedded_tokens,
        embedding_model=embedder.document_model,
        query_embedding_model=embedder.query_model,
        index_dir=index_dir,
    )


def build_index_from_settings(
    settings: AppSettings,
    *,
    companies: Sequence[str] | None = None,
    limit: int | None = None,
    output_dir: Path | None = None,
    use_cache: bool = True,
    on_progress: Callable[[str], None] | None = None,
    existing_task_ids: dict[int, str] | None = None,
) -> BuildReport:
    """High-level helper loading parsed JSONL chunks and building the full hybrid index."""
    chunks = load_all_parsed_chunks(settings.parsed_dir, companies=companies, limit=limit)
    embedder = create_embedder(settings)
    target_dir = output_dir or settings.index_dir
    return build_hybrid_index(
        chunks,
        target_dir,
        embedder,
        use_cache=use_cache,
        on_progress=on_progress,
        existing_task_ids=existing_task_ids,
    )
