"""End-to-end grounded QA engine combining routing, hybrid retrieval, and LLM generation."""

from __future__ import annotations

import time
from typing import Protocol

from openai import OpenAI

from finqa.config import AppSettings, _is_real_api_key
from finqa.index.bm25_index import BM25Index
from finqa.index.embedder import create_embedder
from finqa.index.metrics import (
    MetricsStore,
    format_metrics_tool_block,
    needs_metrics_tool,
    select_requested_metrics,
)
from finqa.index.store import IndexStore
from finqa.models import CitationItem, QARequest, QAResponse, RetrievalScores, RetrievedChunk, TokenUsage
from finqa.rag.pipeline_config import PipelineConfig, get_preset
from finqa.rag.prompts import build_qa_messages, extract_cited_indices
from finqa.rag.retriever import HybridRetriever, create_reranker
from finqa.rag.router import RoutingPlan, route_query


class LLMClient(Protocol):
    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        enable_thinking: bool = False,
    ) -> tuple[str, TokenUsage]:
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
        default_enable_thinking: bool = False,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.default_enable_thinking = default_enable_thinking
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        enable_thinking: bool | None = None,
    ) -> tuple[str, TokenUsage]:
        thinking = self.default_enable_thinking if enable_thinking is None else enable_thinking
        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if "dashscope.aliyuncs.com" in self.base_url.lower() or "qwen" in self.model.lower():
            kwargs["extra_body"] = {"enable_thinking": thinking}
        elif "deepseek" in self.base_url.lower() or "deepseek" in self.model.lower():
            kwargs["extra_body"] = {
                "thinking": {"type": "enabled" if thinking else "disabled"}
            }

        if thinking:
            # Use streaming in thinking mode to avoid idle HTTP disconnects during long CoT generation.
            kwargs["stream"] = True
            kwargs["stream_options"] = {"include_usage": True}

        resp = self.client.chat.completions.create(**kwargs)
        if thinking and not hasattr(resp, "choices"):
            parts: list[str] = []
            raw_usage = None
            for chunk in resp:
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    parts.append(chunk.choices[0].delta.content)
                if getattr(chunk, "usage", None) is not None:
                    raw_usage = chunk.usage
            text = "".join(parts).strip()
        else:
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

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLMClient,
        *,
        config: PipelineConfig | None = None,
        metrics_store=None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.config = config or get_preset("v2_full")
        self.metrics_store = metrics_store

    def _prepare_context(
        self,
        request: QARequest,
    ) -> tuple[RoutingPlan, list[RetrievedChunk], str | None, dict]:
        """Run routing, hybrid retrieval, and optional structured metrics tool pinning."""
        plan = route_query(request, regex_v2=self.config.report_regex_v2)
        retrieved, _embed_tokens = self.retriever.retrieve(
            request.question,
            plan,
            use_rerank=request.use_rerank,
            config=self.config,
        )
        trace = dict(getattr(self.retriever, "last_trace", {}))
        trace.setdefault("preset", self.config.name)
        trace["metrics_tool_used"] = False

        tool_block: str | None = None
        if (
            self.config.metrics_tool
            and self.metrics_store is not None
            and self.metrics_store.exists()
            and needs_metrics_tool(request.question, plan)
        ):
            metric_keys, primary_metric, sort_by_yoy = select_requested_metrics(request.question)
            report_filter = None if plan.resolved_report_type == "all" else plan.resolved_report_type
            metric_records = self.metrics_store.query(
                companies=plan.target_companies,
                report_type=report_filter,
                metrics=metric_keys,
            )
            if metric_records:
                # Pin main-table chunks to the front so they are never truncated and don't consume RAG quota
                unique_row_ids: list[int] = []
                seen_row_ids: set[int] = set()
                for rec in metric_records:
                    if rec.row_idx not in seen_row_ids:
                        seen_row_ids.add(rec.row_idx)
                        unique_row_ids.append(rec.row_idx)

                pinned_map = self.retriever.store.get_chunks_by_indices(unique_row_ids)
                pinned_chunks: list[RetrievedChunk] = []
                pinned_chunk_ids: set[str] = set()
                for row_idx in unique_row_ids:
                    chunk = pinned_map.get(row_idx)
                    if chunk is not None and chunk.chunk_id not in pinned_chunk_ids:
                        pinned_chunk_ids.add(chunk.chunk_id)
                        pinned_chunks.append(
                            RetrievedChunk(
                                chunk=chunk,
                                scores=RetrievalScores(rrf_score=1.0, prior_weight=1.0),
                            )
                        )

                deduped_rag = [
                    item for item in retrieved if item.chunk.chunk_id not in pinned_chunk_ids
                ]
                retrieved = pinned_chunks + deduped_rag

                chunk_id_to_index = {
                    item.chunk.chunk_id: idx for idx, item in enumerate(retrieved, start=1)
                }
                tool_block = format_metrics_tool_block(
                    metric_records,
                    chunk_id_to_index,
                    primary_metric=primary_metric,
                    sort_by_yoy=sort_by_yoy,
                )
                trace["metrics_tool_used"] = True
                trace["metrics_pinned_count"] = len(pinned_chunks)

        return plan, retrieved, tool_block, trace

    def retrieve_only(
        self,
        request: QARequest,
    ) -> tuple[RoutingPlan, list[RetrievedChunk], dict]:
        """Execute routing + retrieval (+ metrics pinning) without calling the LLM."""
        plan, retrieved, _tool_block, trace = self._prepare_context(request)
        return plan, retrieved, trace

    def answer(
        self,
        request: QARequest,
        *,
        llm_override: LLMClient | None = None,
    ) -> QAResponse:
        t0 = time.perf_counter()
        active_llm = llm_override or self.llm
        active_model_name = (
            getattr(active_llm, "model", "")
            or (request.llm_model or "")
        )
        plan, retrieved, tool_block, trace = self._prepare_context(request)

        if not retrieved:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            return QAResponse(
                answer="现有知识库在当前筛选条件下未召回相关财报片段，请尝试放宽公司或报告类型筛选条件后重试。",
                mode=plan.mode,
                resolved_report_type=plan.resolved_report_type,
                detected_companies=plan.detected_companies,
                detected_models=plan.detected_models,
                citations=[],
                llm_model=active_model_name,
                enable_thinking=request.enable_thinking,
                usage=TokenUsage(),
                latency_ms=latency_ms,
                trace=trace,
            )

        messages = build_qa_messages(
            request.question,
            retrieved,
            mode=plan.mode,
            tool_block=tool_block,
        )
        try:
            answer_text, usage = active_llm.generate(
                messages,
                enable_thinking=request.enable_thinking,
            )
        except TypeError:
            answer_text, usage = active_llm.generate(messages)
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
            llm_model=active_model_name,
            enable_thinking=request.enable_thinking,
            usage=usage,
            latency_ms=latency_ms,
            trace=trace,
        )


def create_qa_engine_from_settings(
    settings: AppSettings,
    *,
    preset: str = "v2_full",
    llm_model: str | None = None,
) -> QAEngine:
    """Load persisted hybrid index from settings and wire embedder + LLM."""
    base_url, api_key, resolved_model = settings.resolve_llm_credentials(llm_model)
    if not _is_real_api_key(api_key):
        raise RuntimeError(f"LLM API key is not configured for model '{resolved_model}' in environment / .env")

    store = IndexStore(settings.index_dir)
    store.load()
    bm25 = BM25Index.load(settings.index_dir / "bm25.pkl")
    embedder = create_embedder(settings)
    reranker = create_reranker(settings)
    retriever = HybridRetriever(store=store, bm25=bm25, embedder=embedder, reranker=reranker)
    metrics_store = MetricsStore(store.db_path)
    llm = OpenAICompatibleLLMClient(
        base_url=base_url,
        api_key=api_key,
        model=resolved_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        default_enable_thinking=settings.llm_enable_thinking,
    )
    return QAEngine(
        retriever=retriever,
        llm=llm,
        config=get_preset(preset),
        metrics_store=metrics_store,
    )
