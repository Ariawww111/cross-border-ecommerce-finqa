"""Unit tests for finqa.models (Pydantic schemas and helper methods)."""

import pytest
from pydantic import ValidationError

from finqa.models import (
    BusinessModel,
    ChunkType,
    CitationItem,
    DocumentChunk,
    QARequest,
    QAResponse,
    ReportRecord,
    ReportType,
    RetrievalMode,
    RetrievalScores,
    RetrievedChunk,
)


def test_report_type_labels_and_cninfo_categories() -> None:
    assert ReportType.ANNUAL.label_zh == "年报"
    assert ReportType.ANNUAL.cninfo_category == "category_ndbg_szsh"
    assert ReportType.SEMI_ANNUAL.label_zh == "半年报"
    assert ReportType.SEMI_ANNUAL.cninfo_category == "category_bndbg_szsh"


def test_report_record_auto_populates_report_period() -> None:
    record = ReportRecord(
        company="安克创新",
        stock_code="300866",
        business_model=BusinessModel.OWN_BRAND,
        report_type=ReportType.SEMI_ANNUAL,
        report_year=2026,
        title="安克创新2026年半年度报告",
        file_path="data/pdfs/300866_安克创新_2026_semi_annual.pdf",
    )
    assert record.report_period == "2026半年报"


def test_document_chunk_formatting_and_validation() -> None:
    chunk = DocumentChunk(
        chunk_id="300866_2025_annual_p012_c001",
        company="安克创新",
        stock_code="300866",
        business_model=BusinessModel.OWN_BRAND,
        report_type=ReportType.ANNUAL,
        report_year=2025,
        report_title="安克创新2025年年度报告",
        section="第三节 管理层讨论与分析",
        subsection="一、主要财务数据",
        page_start=12,
        page_end=13,
        chunk_type=ChunkType.TABLE,
        content="单位：元\n| 项目 | 2025年 |\n| --- | --- |\n| 营业收入 | 247.10亿 |",
    )
    assert chunk.report_period == "2025年报"
    assert chunk.char_count == len(chunk.content)
    assert chunk.page_label == "第12~13页"
    assert "安克创新(自有品牌) 2025年报" in chunk.embedding_text()

    header = chunk.citation_header(1)
    assert "[1]" in header
    assert "安克创新（自有品牌）" in header
    assert "2025年报" in header
    assert "第12~13页" in header
    assert "表格" in header

    with pytest.raises(ValidationError):
        DocumentChunk(
            chunk_id="bad_pages",
            company="安克创新",
            stock_code="300866",
            business_model=BusinessModel.OWN_BRAND,
            report_type=ReportType.ANNUAL,
            report_year=2025,
            report_title="测试",
            section="第一节",
            page_start=10,
            page_end=9,
            chunk_type=ChunkType.TEXT,
            content="正文",
        )

    with pytest.raises(ValidationError):
        DocumentChunk(
            chunk_id="empty_content",
            company="安克创新",
            stock_code="300866",
            business_model=BusinessModel.OWN_BRAND,
            report_type=ReportType.ANNUAL,
            report_year=2025,
            report_title="测试",
            section="第一节",
            page_start=1,
            page_end=1,
            chunk_type=ChunkType.TEXT,
            content="   ",
        )


def test_citation_and_qa_models_round_trip() -> None:
    chunk = DocumentChunk(
        chunk_id="002315_2026_semi_annual_p005_c002",
        company="焦点科技",
        stock_code="002315",
        business_model=BusinessModel.B2B_PLATFORM,
        report_type=ReportType.SEMI_ANNUAL,
        report_year=2026,
        report_title="焦点科技2026年半年度报告",
        section="第三节 管理层讨论与分析",
        page_start=5,
        page_end=5,
        chunk_type=ChunkType.TEXT,
        content="中国制造网付费会员数稳步增长。",
    )
    retrieved = RetrievedChunk(
        chunk=chunk,
        scores=RetrievalScores(vec_score=0.88, bm25_score=6.4, rrf_score=0.032),
    )
    citation = CitationItem.from_retrieved(index=1, retrieved=retrieved, cited=True)
    assert citation.company == "焦点科技"
    assert citation.business_model == BusinessModel.B2B_PLATFORM
    assert citation.report_period == "2026半年报"
    assert citation.cited is True

    req = QARequest(question="  焦点科技半年报付费会员情况如何？ ")
    assert req.question == "焦点科技半年报付费会员情况如何？"
    assert req.report_type == "auto"

    resp = QAResponse(
        answer="中国制造网付费会员稳步增长 [1]。",
        mode=RetrievalMode.SINGLE_COMPANY,
        resolved_report_type="semi_annual",
        detected_companies=["焦点科技"],
        detected_models=[BusinessModel.B2B_PLATFORM],
        citations=[citation],
        latency_ms=420,
    )
    payload = resp.model_dump()
    assert payload["citations"][0]["report_type"] == ReportType.SEMI_ANNUAL
    assert payload["citations"][0]["business_model"] == BusinessModel.B2B_PLATFORM

    with pytest.raises(ValidationError):
        QARequest(question="   ")
