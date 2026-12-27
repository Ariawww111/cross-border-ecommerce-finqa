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
from finqa.rag.pipeline_config import PipelineConfig, get_preset
from finqa.rag.query_rewrite import expand_query
from finqa.rag.router import RoutingPlan

_MGMT_INTENT_KEYWORDS: tuple[str, ...] = (
    "风险",
    "经营",
    "战略",
    "竞争",
    "优势",
    "渠道",
    "平台",
    "品牌",
    "布局",
    "举措",
    "体系",
    "业务",
    "应对",
)

_NOTE_EXCLUDE_KEYWORDS: tuple[str, ...] = (
    "应收",
    "存货",
    "减值",
    "关联交易",
    "会计政策",
    "金融工具",
    "附注",
)


def should_apply_section_prior(question: str) -> bool:
    """Return True when the question targets management/qualitative disclosure rather than accounting notes."""
    if any(kw in question for kw in _NOTE_EXCLUDE_KEYWORDS):
        return False
    return any(kw in question for kw in _MGMT_INTENT_KEYWORDS)


def section_prior_weight(section: str) -> float:
    """Compute lightweight section prior multiplier via substring matching."""
    if "管理层讨论与分析" in section or "主要财务指标" in section:
        return 1.3
    if "财务报告" in section:
        return 0.7
    return 1.0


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
        self.last_trace: dict = {}

    def _search_bucket(
        self,
        bm25_query: str,
        query_vec: np.ndarray | None,
        candidate_indices: np.ndarray,
        *,
        limit: int,
        retrieval_mode: str = "hybrid",
        apply_section_prior: bool = False,
    ) -> list[tuple[int, RetrievalScores]]:
        if len(candidate_indices) == 0:
            return []
        pool = max(self.candidate_pool_size, limit * 3)
        vec_hits: list[tuple[int, float]] = []
        bm25_hits: list[tuple[int, float]] = []

        if retrieval_mode in ("hybrid", "vector") and query_vec is not None:
            vec_hits = self.store.vector_search(query_vec, candidate_indices=candidate_indices, top_k=pool)
        if retrieval_mode in ("hybrid", "bm25"):
            bm25_hits = self.bm25.search(bm25_query, candidate_indices=candidate_indices, top_k=pool)

        fused = fuse_rrf(vec_hits, bm25_hits, rrf_k=self.rrf_k)

        if apply_section_prior and fused:
            row_ids = [row_idx for row_idx, _ in fused]
            sec_map = self.store.get_sections_by_indices(row_ids)
            weighted: list[tuple[int, RetrievalScores]] = []
            for row_idx, scores in fused:
                w = section_prior_weight(sec_map.get(row_idx, ""))
                weighted.append(
                    (
                        row_idx,
                        scores.model_copy(
                            update={
                                "prior_weight": w,
                                "rrf_score": round(scores.rrf_score * w, 6),
                            }
                        ),
                    )
                )
            weighted.sort(
                key=lambda item: (item[1].rrf_score, item[1].vec_score, item[1].bm25_score),
                reverse=True,
            )
            fused = weighted

        return fused[:limit]

    def retrieve(
        self,
        query: str,
        plan: RoutingPlan,
        *,
        use_rerank: bool = False,
        config: PipelineConfig | None = None,
    ) -> tuple[list[RetrievedChunk], int]:
        """Return (retrieved chunks with scores, query embedding tokens)."""
        cfg = config or get_preset("v1")
        bm25_query = query
        added_terms: list[str] = []
        if cfg.query_rewrite:
            bm25_query, added_terms = expand_query(query)

        apply_prior = bool(cfg.section_prior and should_apply_section_prior(query))

        query_vec: np.ndarray | None = None
        query_embed_tokens = 0
        if cfg.retrieval_mode in ("hybrid", "vector"):
            query_vec, query_embed_tokens = self.embedder.embed_query(query)

        self.last_trace = {
            "preset": cfg.name,
            "retrieval_mode": cfg.retrieval_mode,
            "rewrite_added": added_terms,
            "section_prior_applied": apply_prior,
        }

        report_filter = None if plan.resolved_report_type == "all" else plan.resolved_report_type

        selected_pairs: list[tuple[int, RetrievalScores]] = []

        if plan.mode == RetrievalMode.SINGLE_COMPANY and plan.target_companies:
            cand = self.store.filter_row_indices(
                companies=plan.target_companies,
                report_type=report_filter,
            )
            fetch_k = plan.top_k * 2 if (use_rerank and self.reranker) else plan.top_k
            selected_pairs = self._search_bucket(
                bm25_query,
                query_vec,
                cand,
                limit=fetch_k,
                retrieval_mode=cfg.retrieval_mode,
                apply_section_prior=apply_prior,
            )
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
                    bm25_query,
                    query_vec,
                    cand,
                    limit=plan.per_company_k,
                    retrieval_mode=cfg.retrieval_mode,
                    apply_section_prior=apply_prior,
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
