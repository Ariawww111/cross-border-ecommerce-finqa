"""Unit and real-data tests for structured financial metrics extraction and SQL tool routing."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from finqa.index.bm25_index import BM25Index
from finqa.index.builder import build_hybrid_index
from finqa.index.embedder import l2_normalize
from finqa.index.metrics import (
    MetricsStore,
    build_metrics_table,
    needs_metrics_tool,
    parse_main_table,
)
from finqa.index.store import IndexStore
from finqa.models import BusinessModel, ChunkType, DocumentChunk, QARequest, ReportType, TokenUsage
from finqa.rag.pipeline_config import get_preset
from finqa.rag.qa_engine import QAEngine
from finqa.rag.retriever import HybridRetriever
from finqa.rag.router import route_query


def test_parse_main_table_standard_and_wrapped() -> None:
    md = """
六、主要会计数据和财务指标
| 项目 | 2025年 | 2024年 | 本年比上年增减 | 2023年 |
| --- | --- | --- | --- | --- |
| 营业收入（元） | 14,666,295,589.93 | 14,795,453,293.25 | -0.87% | 10,929,992,802.32 |
| 归属于上市公司股东 | 2,509,717,178.14 | 2,303,624,287.24 | 8.95% | 1,691,612,756.79 |
| 的净利润（元） |  |  |  |  |
| 加权平均净资产收益 | 14.16% | 14.53% | -0.37% | 11.89% |
| 率 |  |  |  |  |
|  | 2025年末 | 2024年末 | 本年末比上年末增减 | 2023年末 |
| 总资产（元） | 23,624,976,541.85 | 23,104,639,375.15 | 2.25% | 19,683,797,271.17 |
"""
    parsed = parse_main_table(md)
    assert parsed["revenue"].value == pytest.approx(14666295589.93)
    assert parsed["revenue"].yoy_pct == pytest.approx(-0.87)
    assert parsed["net_profit"].value == pytest.approx(2509717178.14)
    assert parsed["net_profit"].yoy_pct == pytest.approx(8.95)
    assert parsed["roe"].value == pytest.approx(14.16)
    assert parsed["total_assets"].value == pytest.approx(23624976541.85)


def test_parse_main_table_with_restatement_columns() -> None:
    md = """
| 项目 | 2025年 | 2024年-调整前 | 2024年-调整后 | 本年比上年增减 |
| --- | --- | --- | --- | --- |
| 项目 |  | 调整前 | 调整后 | 调整后 |
| 营业收入（元） | 2,000,000,000.00 | 1,500,000,000.00 | 1,600,000,000.00 | 25.00% |
| 归属于上市公司股东的净利润（元） | 300,000,000.00 | 200,000,000.00 | 240,000,000.00 | 25.00% |
"""
    parsed = parse_main_table(md)
    assert parsed["revenue"].value == pytest.approx(2e9)
    assert parsed["revenue"].prior_value == pytest.approx(1.6e9)
    assert parsed["revenue"].yoy_pct == pytest.approx(25.0)
    assert parsed["net_profit"].prior_value == pytest.approx(2.4e8)


def test_needs_metrics_tool_intent_routing() -> None:
    # Panoramic ranking -> True
    req1 = QARequest(question="10 家公司 2025 年营收增速谁最快、谁最慢？")
    assert needs_metrics_tool(req1.question, route_query(req1, regex_v2=True)) is True

    # Multi-company comparison -> True
    req2 = QARequest(question="对比乐歌股份与三态股份 2025 年报的营收规模和归母净利润表现")
    assert needs_metrics_tool(req2.question, route_query(req2, regex_v2=True)) is True

    # Single-company two-period comparison -> True
    req3 = QARequest(question="对比华凯易佰 2025 年报与 2026 半年报，营收与归母净利润同比变化趋势如何？")
    assert needs_metrics_tool(req3.question, route_query(req3, regex_v2=True)) is True

    # Pure qualitative single-company risk -> False
    req4 = QARequest(question="跨境通年报里提到的主要风险有哪些？")
    assert needs_metrics_tool(req4.question, route_query(req4, regex_v2=True)) is False

    # Pure channel breakdown -> False
    req5 = QARequest(question="华凯易佰的收入主要来自哪些平台？")
    assert needs_metrics_tool(req5.question, route_query(req5, regex_v2=True)) is False


def test_qa_engine_pins_main_table_and_injects_tool_block(tmp_path: Path) -> None:
    class _FakeEmbedder:
        document_model = "fake"
        query_model = "fake"

        def embed_documents(self, texts: Sequence[str], *, on_progress=None):
            arr = np.ones((len(texts), 8), dtype=np.float32)
            return l2_normalize(arr), len(texts) * 5

        def embed_query(self, text: str):
            return l2_normalize(np.ones(8, dtype=np.float32)), 5

    class _CapturingLLM:
        def __init__(self) -> None:
            self.last_messages: list[dict[str, str]] = []

        def generate(self, messages: list[dict[str, str]], *, enable_thinking: bool = False):
            self.last_messages = messages
            return "安克创新 2025 年营收增速最快（+23.49%）[1]，跨境通最慢（-4.93%）[2]。", TokenUsage(
                prompt_tokens=500, completion_tokens=60, total_tokens=560
            )

    chunks = [
        DocumentChunk(
            chunk_id="anker_main_p7",
            company="安克创新",
            stock_code="300866",
            business_model=BusinessModel.OWN_BRAND,
            report_type=ReportType.ANNUAL,
            report_year=2025,
            report_title="安克创新2025年年度报告",
            section="第二节公司简介和主要财务指标",
            subsection="五、主要会计数据和财务指标",
            page_start=7,
            page_end=7,
            chunk_type=ChunkType.TABLE,
            content=(
                "| 项目 | 2025年 | 2024年 | 本年比上年增减 |\n"
                "| --- | --- | --- | --- |\n"
                "| 营业收入（元） | 30,514,403,376.92 | 24,710,080,329.34 | 23.49% |\n"
                "| 归属于上市公司股东的净利润（元） | 2,545,131,880.40 | 2,114,429,526.95 | 20.37% |"
            ),
        ),
        DocumentChunk(
            chunk_id="kjt_main_p7",
            company="跨境通",
            stock_code="002640",
            business_model=BusinessModel.PLATFORM_SELLER,
            report_type=ReportType.ANNUAL,
            report_year=2025,
            report_title="跨境通2025年年度报告",
            section="第二节公司简介和主要财务指标",
            subsection="六、主要会计数据和财务指标",
            page_start=7,
            page_end=7,
            chunk_type=ChunkType.TABLE,
            content=(
                "| 项目 | 2025年 | 2024年 | 本年比上年增减 |\n"
                "| --- | --- | --- | --- |\n"
                "| 营业收入（元） | 5,437,377,701.16 | 5,719,152,851.00 | -4.93% |\n"
                "| 归属于上市公司股东的净利润（元） | -417,456,790.35 | -478,807,075.55 | 12.81% |"
            ),
        ),
    ]

    index_dir = tmp_path / "idx_metrics"
    embedder = _FakeEmbedder()
    build_hybrid_index(chunks, index_dir, embedder)

    store = IndexStore(index_dir)
    store.load()
    bm25 = BM25Index.load(index_dir / "bm25.pkl")
    metrics_store = MetricsStore(store.db_path)
    assert metrics_store.exists()

    llm = _CapturingLLM()
    engine = QAEngine(
        retriever=HybridRetriever(store=store, bm25=bm25, embedder=embedder),
        llm=llm,
        config=get_preset("v2_full"),
        metrics_store=metrics_store,
    )
    resp = engine.answer(QARequest(question="10 家公司 2025 年营收增速谁最快、谁最慢？"))
    assert resp.trace["metrics_tool_used"] is True
    assert resp.trace["metrics_pinned_count"] == 2
    assert {c.chunk_id for c in resp.citations[:2]} == {"anker_main_p7", "kjt_main_p7"}
    user_prompt = llm.last_messages[1]["content"]
    assert "【结构化指标工具结果" in user_prompt
    assert "安克创新" in user_prompt and "+23.49%" in user_prompt
    assert "跨境通" in user_prompt and "-4.93%" in user_prompt


def test_real_financial_metrics_table_all_20_reports() -> None:
    db_path = Path(__file__).resolve().parent.parent / "data" / "index" / "chunks.db"
    if not db_path.is_file():
        pytest.skip("Real chunks.db not present")

    build_metrics_table(db_path)
    mstore = MetricsStore(db_path)
    rev_rows = mstore.query(metrics=["revenue"])
    np_rows = mstore.query(metrics=["net_profit"])
    assert len(rev_rows) == 20, f"Expected 20 revenue rows, got {len(rev_rows)}"
    assert len(np_rows) == 20, f"Expected 20 net_profit rows, got {len(np_rows)}"

    annual_rev = {r.company: r for r in rev_rows if r.report_type == "annual"}
    assert len(annual_rev) == 10
    assert annual_rev["安克创新"].yoy_pct == pytest.approx(23.49)
    assert annual_rev["跨境通"].yoy_pct == pytest.approx(-4.93)
    assert annual_rev["乐歌股份"].yoy_pct == pytest.approx(18.41)
    assert annual_rev["三态股份"].yoy_pct == pytest.approx(-3.39)
    assert annual_rev["焦点科技"].yoy_pct == pytest.approx(15.22)
