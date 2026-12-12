"""Hybrid retriever: Vector + BM25 + RRF fusion + company-balanced quota + optional Rerank."""

from __future__ import annotations

from typing import Protocol, Sequence

import httpx
import numpy as np

from finqa.config import AppSettings
from finqa.index.bm25_index import BM25Index
from finqa.index.embedder import EmbeddingClient
from finqa.index.store import IndexStore
from finqa.models import RetrievalMode, RetrievalScores, RetrievedChunk
from finqa.rag.router import RoutingPlan


class RerankClient(Protocol):
    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        """Return [(original_doc_idx, relevance_score)] sorted descending."""
        ...


class HttpRerankClient:
    """OpenAI/SiliconFlow/DashScope-compatible HTTP rerank client."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.client = http_client or httpx.Client(timeout=30.0)

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        if not documents:
            return []
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "query": query,
            "documents": list(documents),
            "top_n": min(top_n, len(documents)),
        }
        resp = self.client.post(self.base_url, headers=headers, json=payload)
        resp.raise_for_status()
        body = resp.json()
        items = body.get("results") or (body.get("output") or {}).get("results") or []
        ranked = [
            (int(it["index"]), float(it.get("relevance_score", 0.0)))
            for it in items
        ]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked


def create_reranker(settings: AppSettings) -> RerankClient | None:
    if not settings.rerank_enabled:
        return None
    return HttpRerankClient(
        base_url=settings.rerank_base_url,
        api_key=settings.rerank_api_key,
        model=settings.rerank_model,
    )


def fuse_rrf(
    vec_results: Sequence[tuple[int, float]],
    bm25_results: Sequence[tuple[int, float]],
    *,
    rrf_k: int = 60,
    w_vec: float = 1.0,
    w_bm25: float = 1.0,
) -> list[tuple[int, RetrievalScores]]:
    """Fuse vector and BM25 ranked lists via Reciprocal Rank Fusion (RRF)."""
    vec_score_map: dict[int, float] = {}
    vec_rank_map: dict[int, int] = {}
    for rank, (row_idx, score) in enumerate(vec_results, start=1):
        vec_score_map[row_idx] = score
        vec_rank_map[row_idx] = rank

    bm25_score_map: dict[int, float] = {}
    bm25_rank_map: dict[int, int] = {}
    for rank, (row_idx, score) in enumerate(bm25_results, start=1):
        bm25_score_map[row_idx] = score
        bm25_rank_map[row_idx] = rank

    all_ids = set(vec_score_map) | set(bm25_score_map)
    fused: list[tuple[int, RetrievalScores]] = []
    for row_idx in all_ids:
        rrf = 0.0
        if row_idx in vec_rank_map:
            rrf += w_vec / (rrf_k + vec_rank_map[row_idx])
        if row_idx in bm25_rank_map:
            rrf += w_bm25 / (rrf_k + bm25_rank_map[row_idx])
        fused.append(
            (
                row_idx,
                RetrievalScores(
                    vec_score=round(vec_score_map.get(row_idx, 0.0), 6),
                    bm25_score=round(bm25_score_map.get(row_idx, 0.0), 6),
                    rrf_score=round(rrf, 6),
                ),
            )
        )

    fused.sort(key=lambda item: (item[1].rrf_score, item[1].vec_score, item[1].bm25_score), reverse=True)
    return fused


class HybridRetriever:
    """Executes company/report-type filtered hybrid retrieval with balanced multi-company quotas."""

    def __init__(
        self,
        store: IndexStore,
        bm25: BM25Index,
        embedder: EmbeddingClient,
        *,
        reranker: RerankClient | None = None,
        candidate_pool_size: int = 30,
        rrf_k: int = 60,
    ) -> None:
        self.store = store
        self.bm25 = bm25
        self.embedder = embedder
        self.reranker = reranker
        self.candidate_pool_size = candidate_pool_size
        self.rrf_k = rrf_k

    def _search_bucket(
        self,
        query: str,
        query_vec: np.ndarray,
        candidate_indices: np.ndarray,
        *,
        limit: int,
    ) -> list[tuple[int, RetrievalScores]]:
        if len(candidate_indices) == 0:
            return []
        pool = max(self.candidate_pool_size, limit * 3)
        vec_hits = self.store.vector_search(query_vec, candidate_indices=candidate_indices, top_k=pool)
        bm25_hits = self.bm25.search(query, candidate_indices=candidate_indices, top_k=pool)
        fused = fuse_rrf(vec_hits, bm25_hits, rrf_k=self.rrf_k)
        return fused[:limit]

    def retrieve(
        self,
        query: str,
        plan: RoutingPlan,
        *,
        use_rerank: bool = False,
    ) -> tuple[list[RetrievedChunk], int]:
        """Return (retrieved chunks with scores, query embedding tokens)."""
        query_vec, query_embed_tokens = self.embedder.embed_query(query)
        report_filter = None if plan.resolved_report_type == "all" else plan.resolved_report_type

        selected_pairs: list[tuple[int, RetrievalScores]] = []

        if plan.mode == RetrievalMode.SINGLE_COMPANY and plan.target_companies:
            cand = self.store.filter_row_indices(
                companies=plan.target_companies,
                report_type=report_filter,
            )
            fetch_k = plan.top_k * 2 if (use_rerank and self.reranker) else plan.top_k
            selected_pairs = self._search_bucket(query, query_vec, cand, limit=fetch_k)
        else:
            # Multi-company or panoramic: allocate balanced quota per target company.
            seen_rows: set[int] = set()
            for company in plan.target_companies:
                cand = self.store.filter_row_indices(
                    companies=[company],
                    report_type=report_filter,
                )
                if len(cand) == 0:
                    continue
                bucket_hits = self._search_bucket(
                    query,
                    query_vec,
                    cand,
                    limit=plan.per_company_k,
                )
                for row_idx, scores in bucket_hits:
                    if row_idx not in seen_rows:
                        seen_rows.add(row_idx)
                        selected_pairs.append((row_idx, scores))

        if not selected_pairs:
            return [], query_embed_tokens

        chunk_map = self.store.get_chunks_by_indices([row_idx for row_idx, _ in selected_pairs])
        retrieved: list[RetrievedChunk] = [
            RetrievedChunk(chunk=chunk_map[row_idx], scores=scores)
            for row_idx, scores in selected_pairs
            if row_idx in chunk_map
        ]

        if use_rerank and self.reranker is not None and len(retrieved) > 1:
            final_limit = (
                plan.top_k
                if plan.mode == RetrievalMode.SINGLE_COMPANY
                else len(retrieved)
            )
            docs = [item.chunk.embedding_text() for item in retrieved]
            reranked = self.reranker.rerank(query, docs, top_n=final_limit)
            reordered: list[RetrievedChunk] = []
            for doc_idx, r_score in reranked:
                if 0 <= doc_idx < len(retrieved):
                    orig = retrieved[doc_idx]
                    updated_scores = orig.scores.model_copy(
                        update={"rerank_score": round(r_score, 6)}
                    )
                    reordered.append(RetrievedChunk(chunk=orig.chunk, scores=updated_scores))
            retrieved = reordered

        return retrieved, query_embed_tokens
