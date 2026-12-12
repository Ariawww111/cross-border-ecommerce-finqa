"""Unit tests for PDF parsing, table restoration, cross-page stitching, and chunking."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from finqa.ingest.chunker import (
    chunk_parsed_blocks,
    load_chunks_jsonl,
    save_chunks_jsonl,
)
from finqa.ingest.pdf_parser import (
    PageElement,
    ParsedBlock,
    clean_cell_text,
    merge_elements_to_blocks,
    normalize_table_rows,
    parse_pdf_to_blocks,
    rows_to_markdown,
)
from finqa.models import BusinessModel, ChunkType, ReportRecord, ReportType


def _sample_report_record() -> ReportRecord:
    return ReportRecord(
        company="安克创新",
        stock_code="300866",
        business_model=BusinessModel.OWN_BRAND,
        report_type=ReportType.ANNUAL,
        report_year=2025,
        title="2025年年度报告",
        file_path="data/pdfs/300866_安克创新_2025_annual.pdf",
    )


def test_clean_cell_text_handles_cjk_wrapping_english_and_pipes() -> None:
    assert clean_cell_text("归属于上市公司股东的\n净利润（元）") == "归属于上市公司股东的净利润（元）"
    assert clean_cell_text("Amazon\nMarketplace") == "Amazon Marketplace"
    assert clean_cell_text("A | B") == r"A \| B"
    assert clean_cell_text(None) == ""


def test_normalize_table_rows_merges_two_row_headers_and_vertical_categories() -> None:
    raw_rows = [
        ["销售\n渠道", "销售模式", "平台名\n称", "2025年1-12月", None, "2024年1-12月", None, "同比变动"],
        [None, None, None, "收入金额\n（万元）", "占总营业收\n入比", "收入金额\n（万元）", "占总营业收\n入比", None],
        ["线上", "第三方平台", "亚马逊", "1,595,544.57", "52.29%", "1,341,771.65", "54.30%", "18.91%"],
        [None, None, "其他", "233,691.90", "7.66%", "167,884.42", "6.79%", "39.20%"],
        [None, "自有平台", "官网", "313,484.26", "10.27%", "250,369.54", "10.13%", "25.21%"],
        [None, "线上收入小计", None, "2,142,720.73", "70.22%", "1,760,025.61", "71.23%", "21.74%"],
        ["线下", "线下收入小计", None, "908,719.61", "29.78%", "710,982.42", "28.77%", "27.81%"],
    ]

    norm = normalize_table_rows(raw_rows)
    assert len(norm) == 6  # 1 merged header + 5 data rows
    assert norm[0] == [
        "销售渠道",
        "销售模式",
        "平台名称",
        "2025年1-12月-收入金额（万元）",
        "2025年1-12月-占总营业收入比",
        "2024年1-12月-收入金额（万元）",
        "2024年1-12月-占总营业收入比",
        "同比变动",
    ]
    # Vertical merged category cells carried down accurately:
    assert norm[2][:3] == ["线上", "第三方平台", "其他"]
    assert norm[3][:3] == ["线上", "自有平台", "官网"]
    assert norm[4][:3] == ["线上", "线上收入小计", ""]
    assert norm[5][:3] == ["线下", "线下收入小计", ""]


def test_normalize_table_rows_preserves_section_divider_rows() -> None:
    raw_rows = [
        ["", "2025年", None, "2024年", None],
        [None, "金额", "占比", "金额", "占比"],
        ["分产品", None, None, None, None],
        ["充电储能类", "15,401,752,793.44", "50.47%", "12,667,006,821.10", "51.26%"],
    ]
    norm = normalize_table_rows(raw_rows)
    assert norm[0] == ["", "2025年-金额", "2025年-占比", "2024年-金额", "2024年-占比"]
    assert norm[1] == ["分产品", "", "", "", ""]
    md = rows_to_markdown(norm)
    assert md.startswith("| 项目 | 2025年-金额 | 2025年-占比 | 2024年-金额 | 2024年-占比 |")


def test_merge_elements_stitches_cross_page_table_and_attaches_unit() -> None:
    elements = [
        PageElement(
            kind="text",
            page_num=7,
            bbox=(50, 200, 500, 240),
            text="五、主要会计数据和财务指标\n单位：元",
            section="第二节 公司简介和主要财务指标",
            subsection="五、主要会计数据和财务指标",
        ),
        PageElement(
            kind="table",
            page_num=7,
            bbox=(50, 260, 500, 700),
            rows=[
                ["项目", "2025年", "2024年"],
                ["营业收入", "30,514,403,376.92", "24,710,080,329.34"],
            ],
            section="第二节 公司简介和主要财务指标",
            subsection="五、主要会计数据和财务指标",
        ),
        PageElement(
            kind="table",
            page_num=8,
            bbox=(50, 80, 500, 200),
            rows=[
                ["项目", "2025年", "2024年"],
                ["归母净利润", "2,545,131,880.40", "2,114,429,526.95"],
            ],
            section="第二节 公司简介和主要财务指标",
            subsection="五、主要会计数据和财务指标",
        ),
    ]

    blocks = merge_elements_to_blocks(elements)
    assert len(blocks) == 2
    table_blk = blocks[1]
    assert table_blk.kind == "table"
    assert table_blk.page_start == 7
    assert table_blk.page_end == 8
    # Repeated header deduplicated: 1 header + 2 data rows
    assert len(table_blk.table_rows) == 3
    assert "单位：元" in table_blk.context_prefix


def test_chunk_parsed_blocks_splits_huge_table_with_repeated_header_and_jsonl(tmp_path: Path) -> None:
    report = _sample_report_record()
    long_rows = [["科目", "2025年金额", "2024年金额"]] + [
        [f"财务附注明细科目名称_{i:02d}", f"{i * 1000000:,.2f}", f"{i * 900000:,.2f}"]
        for i in range(1, 35)
    ]
    blocks = [
        ParsedBlock(
            kind="text",
            section="第一节 重要提示",
            subsection="",
            page_start=2,
            page_end=2,
            text="本公司董事会保证年度报告内容真实准确完整。",
        ),
        ParsedBlock(
            kind="text",
            section="第十节 财务报告",
            subsection="七、合并财务报表项目注释",
            page_start=110,
            page_end=110,
            text="以下为合并财务报表重要项目明细。",
        ),
        ParsedBlock(
            kind="table",
            section="第十节 财务报告",
            subsection="七、合并财务报表项目注释",
            page_start=110,
            page_end=111,
            table_rows=long_rows,
            text=rows_to_markdown(long_rows),
            context_prefix="单位：元",
        ),
    ]

    chunks = chunk_parsed_blocks(blocks, report, table_max_chars=500)
    text_chunks = [c for c in chunks if c.chunk_type == ChunkType.TEXT]
    table_chunks = [c for c in chunks if c.chunk_type == ChunkType.TABLE]

    # Section boundary respected (2 separate text chunks for 2 sections)
    assert len(text_chunks) == 2
    assert text_chunks[0].section == "第一节 重要提示"
    assert text_chunks[1].section == "第十节 财务报告"

    # Large table split into multiple chunks, each repeating unit + header
    assert len(table_chunks) >= 2
    for tc in table_chunks:
        assert tc.company == "安克创新"
        assert tc.business_model == BusinessModel.OWN_BRAND
        assert tc.report_period == "2025年报"
        assert tc.page_start == 110
        assert tc.page_end == 111
        assert "单位：元" in tc.content
        assert "| 科目 | 2025年金额 | 2024年金额 |" in tc.content

    jsonl_path = tmp_path / "chunks.jsonl"
    save_chunks_jsonl(chunks, jsonl_path)
    reloaded = load_chunks_jsonl(jsonl_path)
    assert len(reloaded) == len(chunks)
    assert reloaded[0].chunk_id == chunks[0].chunk_id


def test_parse_synthetic_ruled_table_pdf_deduplicates_body_text(tmp_path: Path) -> None:
    pdf_path = tmp_path / "synthetic_report.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)

    # Header (should be stripped)
    page.insert_text((50, 30), "Sample Corp 2025 annual report")
    page.insert_text((290, 45), "1")

    # Body paragraph above table
    page.insert_text((50, 120), "Revenue summary table:")

    # Draw a simple 3x3 ruled grid at y=150..240
    xs = [50, 200, 350, 500]
    ys = [150, 180, 210, 240]
    for y in ys:
        page.draw_line((xs[0], y), (xs[-1], y))
    for x in xs:
        page.draw_line((x, ys[0]), (x, ys[-1]))

    grid = [
        ["Metric", "2025", "2024"],
        ["Revenue", "30514", "24710"],
        ["NetProfit", "2545", "2114"],
    ]
    for r_idx, row in enumerate(grid):
        for c_idx, val in enumerate(row):
            page.insert_text((xs[c_idx] + 10, ys[r_idx] + 20), val)

    # Body paragraph below table
    page.insert_text((50, 300), "End of summary section.")
    doc.save(pdf_path)
    doc.close()

    blocks = parse_pdf_to_blocks(pdf_path)
    table_blocks = [b for b in blocks if b.kind == "table"]
    text_blocks = [b for b in blocks if b.kind == "text"]

    assert len(table_blocks) == 1
    assert "| Metric | 2025 | 2024 |" in table_blocks[0].text
    assert "| Revenue | 30514 | 24710 |" in table_blocks[0].text
    assert "| NetProfit | 2545 | 2114 |" in table_blocks[0].text

    combined_text = "\n".join(b.text for b in text_blocks)
    assert "Revenue summary table" in combined_text
    assert "End of summary section" in combined_text
    # Table cells must NOT duplicate inside body text blocks:
    assert "30514" not in combined_text
    assert "2545" not in combined_text


def test_real_parsed_corpus_if_present_is_complete_and_unique() -> None:
    parsed_dir = Path(__file__).resolve().parent.parent / "data" / "parsed"
    jsonl_files = sorted(parsed_dir.glob("*.jsonl")) if parsed_dir.is_dir() else []
    if len(jsonl_files) < 20:
        return

    assert len(jsonl_files) == 20
    seen_ids: set[str] = set()
    companies: set[str] = set()
    report_types: dict[str, set[ReportType]] = {}

    for path in jsonl_files:
        chunks = load_chunks_jsonl(path)
        assert len(chunks) >= 200, f"Too few chunks in {path.name}: {len(chunks)}"
        table_count = sum(1 for c in chunks if c.chunk_type == ChunkType.TABLE)
        text_count = sum(1 for c in chunks if c.chunk_type == ChunkType.TEXT)
        assert table_count >= 50, f"Too few table chunks in {path.name}: {table_count}"
        assert text_count >= 50, f"Too few text chunks in {path.name}: {text_count}"

        for c in chunks:
            assert c.chunk_id not in seen_ids, f"Duplicate chunk_id: {c.chunk_id}"
            seen_ids.add(c.chunk_id)
            companies.add(c.company)
            report_types.setdefault(c.company, set()).add(c.report_type)

    assert len(companies) == 10
    for company, rtypes in report_types.items():
        assert rtypes == {ReportType.ANNUAL, ReportType.SEMI_ANNUAL}, (
            f"{company} missing report type: {rtypes}"
        )

