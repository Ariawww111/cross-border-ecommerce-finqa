"""FastAPI backend serving the grounded financial report QA API and split-pane Web UI."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from finqa.config import AppSettings, COMPANIES, COMPANY_BY_NAME, _is_real_api_key, load_settings
from finqa.index.store import IndexStore
from finqa.models import BusinessModel, QARequest, QAResponse
from finqa.rag.qa_engine import OpenAICompatibleLLMClient, QAEngine, create_qa_engine_from_settings


STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    *,
    settings: AppSettings | None = None,
    store: IndexStore | None = None,
    engine: QAEngine | None = None,
) -> FastAPI:
    """Create and wire the FastAPI application (supports injecting mocks in tests)."""
    app_settings = settings or load_settings()
    app = FastAPI(
        title="跨境电商上市公司财报问答知识库",
        version="0.1.0",
        description="10 家深交所跨境电商上市公司 2025 年报 + 2026 半年报混合检索问答系统（MVP）",
    )

    state: dict = {
        "settings": app_settings,
        "store": store,
        "engine": engine,
        "engine_injected": engine is not None,
        "llm_clients": {},
    }

    def _get_llm_override(model_name: str | None) -> OpenAICompatibleLLMClient | None:
        if not model_name or not model_name.strip():
            return None
        requested = model_name.strip()
        if requested == app_settings.llm_model:
            return None
        if state["engine_injected"] and not (
            app_settings.deepseek_configured or app_settings.llm_configured
        ):
            return None
        cached = state["llm_clients"].get(requested)
        if cached is not None:
            return cached
        base_url, api_key, resolved_model = app_settings.resolve_llm_credentials(requested)
        if not _is_real_api_key(api_key):
            raise HTTPException(
                status_code=400,
                detail=f"模型 {resolved_model} 尚未在 .env 中配置有效的 API Key",
            )
        client = OpenAICompatibleLLMClient(
            base_url=base_url,
            api_key=api_key,
            model=resolved_model,
            temperature=app_settings.llm_temperature,
            max_tokens=app_settings.llm_max_tokens,
            default_enable_thinking=app_settings.llm_enable_thinking,
        )
        state["llm_clients"][requested] = client
        return client

    def _get_store() -> IndexStore:
        if state["store"] is None:
            idx_store = IndexStore(app_settings.index_dir)
            if idx_store.exists():
                idx_store.load()
            state["store"] = idx_store
        return state["store"]

    def _get_engine() -> QAEngine:
        if state["engine"] is None:
            try:
                state["engine"] = create_qa_engine_from_settings(app_settings)
            except Exception as exc:
                raise HTTPException(status_code=503, detail=f"QA 引擎尚未就绪：{exc}") from exc
        return state["engine"]

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_html = STATIC_DIR / "index.html"
        if not index_html.is_file():
            raise HTTPException(status_code=404, detail="Frontend index.html not found")
        return FileResponse(index_html)

    @app.get("/api/health")
    def health() -> dict:
        idx_store = _get_store()
        indexed_companies = 0
        indexed_reports = 0
        total_chunks = 0
        dimensions = 0
        if idx_store.exists():
            if idx_store._embeddings is None:
                idx_store.load()
            stats = idx_store.get_company_report_stats()
            indexed_companies = len(stats)
            indexed_reports = sum(len(item["reports"]) for item in stats)
            total_chunks = idx_store.total_chunks
            dimensions = idx_store.dimensions

        available_models = [
            {
                "id": app_settings.llm_model,
                "label": f"{app_settings.llm_model}（低成本 / 全景默认）",
                "available": app_settings.llm_configured,
            }
        ]
        if app_settings.llm_model != "deepseek-flash":
            available_models.append(
                {
                    "id": "deepseek-flash",
                    "label": "deepseek-flash（极速响应 / 0幻觉）",
                    "available": app_settings.deepseek_configured or app_settings.llm_configured,
                }
            )

        return {
            "status": "ok",
            "indexed_companies": indexed_companies,
            "indexed_reports": indexed_reports,
            "total_chunks": total_chunks,
            "dimensions": dimensions,
            "llm_model": app_settings.llm_model,
            "available_models": available_models,
            "llm_enable_thinking_default": app_settings.llm_enable_thinking,
            "embedding_model": app_settings.embedding_model,
            "query_embedding_model": app_settings.effective_query_embedding_model,
            "rerank_enabled": app_settings.rerank_enabled,
        }

    @app.get("/api/companies")
    def list_companies() -> dict:
        idx_store = _get_store()
        stats_by_name: dict[str, dict] = {}
        if idx_store.exists():
            if idx_store._embeddings is None:
                idx_store.load()
            for item in idx_store.get_company_report_stats():
                stats_by_name[item["company"]] = item

        companies_payload = []
        for comp in COMPANIES:
            stat = stats_by_name.get(comp.name)
            companies_payload.append(
                {
                    "company": comp.name,
                    "stock_code": comp.stock_code,
                    "ts_code": comp.ts_code,
                    "board": comp.board,
                    "business_model": comp.business_model.value,
                    "business_focus": comp.business_focus,
                    "reports": stat["reports"] if stat else [],
                }
            )

        models_summary = [
            {
                "label": bm.value,
                "companies": [c.name for c in COMPANIES if c.business_model == bm],
            }
            for bm in BusinessModel
        ]
        return {
            "companies": companies_payload,
            "business_models": models_summary,
        }

    @app.post("/api/qa", response_model=QAResponse)
    def ask_question(request: QARequest) -> QAResponse:
        qa_engine = _get_engine()
        llm_override = _get_llm_override(request.llm_model)
        try:
            if llm_override is not None:
                return qa_engine.answer(request, llm_override=llm_override)
            return qa_engine.answer(request)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"问答处理失败：{exc}") from exc

    @app.get("/api/chunks/{chunk_id}")
    def get_chunk(chunk_id: str) -> dict:
        idx_store = _get_store()
        if not idx_store.exists():
            raise HTTPException(status_code=503, detail="索引尚未构建")
        found = idx_store.get_chunk_by_id(chunk_id)
        if found is None:
            raise HTTPException(status_code=404, detail=f"未找到切片：{chunk_id}")
        row_idx, chunk = found
        prev_id, next_id = idx_store.get_adjacent_chunk_ids(
            row_idx, chunk.company, chunk.report_type.value
        )
        comp = COMPANY_BY_NAME.get(chunk.company)
        return {
            "chunk": chunk.model_dump(mode="json"),
            "stock_ts_code": comp.ts_code if comp else chunk.stock_code,
            "prev_chunk_id": prev_id,
            "next_chunk_id": next_id,
        }

    return app
