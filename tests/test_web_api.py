"""Unit and contract tests for M5: FastAPI web endpoints, frontend serving, and enable_thinking."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

from fastapi.testclient import TestClient
import numpy as np

from finqa.config import load_settings
from finqa.index.bm25_index import BM25Index
from finqa.index.builder import build_hybrid_index
from finqa.index.embedder import l2_normalize
from finqa.index.store import IndexStore
from finqa.models import BusinessModel, ChunkType, DocumentChunk, ReportType, TokenUsage
from finqa.rag.qa_engine import OpenAICompatibleLLMClient, QAEngine
from finqa.rag.retriever import HybridRetriever
from finqa.web.app import create_app


class _FakeEmbedder:
    document_model = "fake-doc"
    query_model = "fake-query"

    @staticmethod
    def _vec(text: str) -> np.ndarray:
        v = np.zeros(8, dtype=np.float32)
        for i, kw in enumerate(["安克创新", "营业收入", "亚马逊", "乐歌股份", "海外仓", "半年报", "年报", "毛利率"]):
            if kw in text:
                v[i] += 2.0
        v[0] += 0.1
        return l2_normalize(v)

    def embed_documents(self, texts: Sequence[str], *, on_progress=None) -> tuple[np.ndarray, int]:
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32), 100

    def embed_query(self, text: str) -> tuple[np.ndarray, int]:
        return self._vec(text), 10


class _RecordingLLM:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        enable_thinking: bool = False,
    ) -> tuple[str, TokenUsage]:
        self.calls.append({"messages": messages, "enable_thinking": enable_thinking})
        return (
            "安克创新 2025 年报营业收入为 **305.14 亿元**，亚马逊占比 **52.29%** [1]。",
            TokenUsage(prompt_tokens=850, completion_tokens=120, total_tokens=970),
        )


def _build_test_app(tmp_path: Path) -> tuple[TestClient, _RecordingLLM]:
    chunks = [
        DocumentChunk(
            chunk_id="300866_2025_annual_p023_c0001",
            company="安克创新",
            stock_code="300866",
            business_model=BusinessModel.OWN_BRAND,
            report_type=ReportType.ANNUAL,
            report_year=2025,
            report_title="安克创新2025年年度报告",
            section="第三节 管理层讨论与分析",
            subsection="分渠道收入情况",
            page_start=23,
            page_end=23,
            chunk_type=ChunkType.TABLE,
            content="| 平台 | 金额 | 占比 |\n| --- | --- | --- |\n| 亚马逊 | 1,595,544.57万元 | 52.29% |",
        ),
        DocumentChunk(
            chunk_id="300866_2025_annual_p023_c0002",
            company="安克创新",
            stock_code="300866",
            business_model=BusinessModel.OWN_BRAND,
            report_type=ReportType.ANNUAL,
            report_year=2025,
            report_title="安克创新2025年年度报告",
            section="第三节 管理层讨论与分析",
            page_start=23,
            page_end=23,
            chunk_type=ChunkType.TEXT,
            content="安克创新2025年营业收入合计305.14亿元。",
        ),
        DocumentChunk(
            chunk_id="300729_2026_semi_annual_p012_c0003",
            company="乐歌股份",
            stock_code="300729",
            business_model=BusinessModel.SERVICE_HYBRID,
            report_type=ReportType.SEMI_ANNUAL,
            report_year=2026,
            report_title="乐歌股份2026年半年度报告",
            section="第三节 管理层讨论与分析",
            page_start=12,
            page_end=12,
            chunk_type=ChunkType.TEXT,
            content="乐歌股份2026半年报公共海外仓面积持续扩大。",
        ),
    ]
    embedder = _FakeEmbedder()
    index_dir = tmp_path / "index"
    build_hybrid_index(chunks, index_dir, embedder, use_cache=False)

    store = IndexStore(index_dir)
    store.load()
    bm25 = BM25Index.load(index_dir / "bm25.pkl")
    llm = _RecordingLLM()
    engine = QAEngine(retriever=HybridRetriever(store=store, bm25=bm25, embedder=embedder), llm=llm)
    settings = load_settings(environ={"DATA_DIR": str(tmp_path)})
    app = create_app(settings=settings, store=store, engine=engine)
    return TestClient(app), llm


def test_frontend_health_and_companies_endpoints(tmp_path: Path) -> None:
    client, _ = _build_test_app(tmp_path)

    home = client.get("/")
    assert home.status_code == 200
    assert "跨境电商上市公司财报问答知识库" in home.text
    assert 'id="enableThinkingToggle"' in home.text
    assert 'id="llmModelSelect"' in home.text

    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["indexed_companies"] == 2
    assert health["total_chunks"] == 3
    assert health["llm_model"] == "qwen3.8-flash"
    assert health["llm_enable_thinking_default"] is False
    assert [m["id"] for m in health["available_models"]] == ["qwen3.8-flash", "deepseek-flash"]

    comp = client.get("/api/companies").json()
    assert len(comp["companies"]) == 10
    assert len(comp["business_models"]) == 4
    assert {m["label"] for m in comp["business_models"]} == {
        "自有品牌",
        "平台型卖家",
        "服务型/复合型",
        "B2B 平台",
    }


def test_qa_endpoint_enable_thinking_toggle_and_citations(tmp_path: Path) -> None:
    client, llm = _build_test_app(tmp_path)

    # Default request: enable_thinking must be False
    r1 = client.post("/api/qa", json={"question": "安克创新2025年报亚马逊占比多少？"})
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["enable_thinking"] is False
    assert llm.calls[-1]["enable_thinking"] is False
    assert body1["mode"] == "single_company"
    assert body1["resolved_report_type"] == "annual"
    assert len(body1["citations"]) >= 1
    assert body1["citations"][0]["cited"] is True
    assert body1["usage"]["total_tokens"] == 970

    # Explicit opt-in: enable_thinking=True + custom model selection
    r2 = client.post(
        "/api/qa",
        json={
            "question": "安克创新2025年报营收多少？",
            "enable_thinking": True,
            "llm_model": "deepseek-flash",
        },
    )
    assert r2.status_code == 200
    assert r2.json()["enable_thinking"] is True
    assert r2.json()["llm_model"] == "deepseek-flash"
    assert llm.calls[-1]["enable_thinking"] is True

    # Blank question rejected cleanly
    r_bad = client.post("/api/qa", json={"question": "   "})
    assert r_bad.status_code == 422


def test_chunk_detail_endpoint(tmp_path: Path) -> None:
    client, _ = _build_test_app(tmp_path)

    resp = client.get("/api/chunks/300866_2025_annual_p023_c0001")
    assert resp.status_code == 200
    data = resp.json()
    assert data["chunk"]["company"] == "安克创新"
    assert data["prev_chunk_id"] is None
    assert data["next_chunk_id"] == "300866_2025_annual_p023_c0002"

    missing = client.get("/api/chunks/nonexistent")
    assert missing.status_code == 404


def test_openai_compatible_llm_passes_enable_thinking_extra_body() -> None:
    captured_kwargs: list[dict] = []

    class _DummyCompletions:
        def create(self, **kwargs):
            captured_kwargs.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="测试回答 [1]"))],
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            )

    llm = OpenAICompatibleLLMClient(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key="sk-test",
        model="qwen3.8-flash",
        default_enable_thinking=False,
    )
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=_DummyCompletions()))  # type: ignore[assignment]

    llm.generate([{"role": "user", "content": "hi"}])
    assert captured_kwargs[-1]["extra_body"] == {"enable_thinking": False}

    llm.generate([{"role": "user", "content": "hi"}], enable_thinking=True)
    assert captured_kwargs[-1]["extra_body"] == {"enable_thinking": True}

    ds_llm = OpenAICompatibleLLMClient(
        base_url="https://api.deepseek.com/v1",
        api_key="sk-ds-test",
        model="deepseek-flash",
        default_enable_thinking=False,
    )
    ds_llm.client = SimpleNamespace(chat=SimpleNamespace(completions=_DummyCompletions()))  # type: ignore[assignment]

    ds_llm.generate([{"role": "user", "content": "hi"}])
    assert captured_kwargs[-1]["extra_body"] == {"thinking": {"type": "disabled"}}

    ds_llm.generate([{"role": "user", "content": "hi"}], enable_thinking=True)
    assert captured_kwargs[-1]["extra_body"] == {"thinking": {"type": "enabled"}}


def test_deliverable_screenshots_exist_and_are_valid_png() -> None:
    screenshots_dir = Path(__file__).resolve().parent.parent / "docs" / "screenshots"
    for name in ("qa_single_company.png", "qa_cross_company.png"):
        path = screenshots_dir / name
        assert path.is_file(), f"Missing deliverable screenshot: {path}"
        data = path.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {path}"
        assert len(data) > 20_000, f"Screenshot unexpectedly small: {path}"

