"""End-to-end grounded QA engine combining routing, hybrid retrieval, and LLM generation."""

from __future__ import annotations

import time
from typing import Protocol

from openai import OpenAI

from finqa.config import AppSettings
from finqa.index.bm25_index import BM25Index
from finqa.index.embedder import create_embedder
from finqa.index.store import IndexStore
from finqa.models import CitationItem, QARequest, QAResponse, TokenUsage
from finqa.rag.prompts import build_qa_messages, extract_cited_indices
from finqa.rag.retriever import HybridRetriever, create_reranker
from finqa.rag.router import route_query


class LLMClient(Protocol):
    def generate(self, messages: list[dict[str, str]]) -> tuple[str, TokenUsage]:
        """Generate assistant text and report token usage."""
        ...


class OpenAICompatibleLLMClient:
    """OpenAI-compatible chat completion client (defaults to DashScope qwen3.8-flash)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def generate(self, messages: list[dict[str, str]]) -> tuple[str, TokenUsage]:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        text = (resp.choices[0].message.content or "").strip()
        raw_usage = resp.usage
        usage = TokenUsage(
            prompt_tokens=int(getattr(raw_usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(raw_usage, "completion_tokens", 0) or 0),
            total_tokens=int(getattr(raw_usage, "total_tokens", 0) or 0),
        )
        return text, usage


class QAEngine:
    """Coordinates query routing, hybrid retrieval, LLM generation, and citation verification."""

    def __init__(self, retriever: HybridRetriever, llm: LLMClient) -> None:
        self.retriever = retriever
        self.llm = llm

    def answer(self, request: QARequest) -> QAResponse:
        t0 = time.perf_counter()
        plan = route_query(request)
        retrieved, _embed_tokens = self.retriever.retrieve(
            request.question,
            plan,
            use_rerank=request.use_rerank,
        )

        if not retrieved:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            return QAResponse(
                answer="现有知识库在当前筛选条件下未召回相关财报片段，请尝试放宽公司或报告类型筛选条件后重试。",
                mode=plan.mode,
                resolved_report_type=plan.resolved_report_type,
                detected_companies=plan.detected_companies,
                detected_models=plan.detected_models,
                citations=[],
                usage=TokenUsage(),
                latency_ms=latency_ms,
            )

        messages = build_qa_messages(request.question, retrieved, mode=plan.mode)
        answer_text, usage = self.llm.generate(messages)
        cited_indices = extract_cited_indices(answer_text, max_index=len(retrieved))

        citations = [
            CitationItem.from_retrieved(
                index=idx,
                retrieved=item,
                cited=(idx in cited_indices),
            )
            for idx, item in enumerate(retrieved, start=1)
        ]

        latency_ms = int((time.perf_counter() - t0) * 1000)
        return QAResponse(
            answer=answer_text,
            mode=plan.mode,
            resolved_report_type=plan.resolved_report_type,
            detected_companies=plan.detected_companies,
            detected_models=plan.detected_models,
            citations=citations,
            usage=usage,
            latency_ms=latency_ms,
        )


def create_qa_engine_from_settings(settings: AppSettings) -> QAEngine:
    """Load persisted hybrid index from settings and wire DashScope embedder + LLM."""
    if not settings.llm_configured:
        raise RuntimeError("LLM API key is not configured in environment / .env")

    store = IndexStore(settings.index_dir)
    store.load()
    bm25 = BM25Index.load(settings.index_dir / "bm25.pkl")
    embedder = create_embedder(settings)
    reranker = create_reranker(settings)
    retriever = HybridRetriever(store=store, bm25=bm25, embedder=embedder, reranker=reranker)
    llm = OpenAICompatibleLLMClient(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )
    return QAEngine(retriever=retriever, llm=llm)
