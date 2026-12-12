"""Unit tests for finqa.ingest.cninfo (CNINFO query filtering, download, and manifest)."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
import httpx
import pytest

from finqa.config import get_company
from finqa.ingest.cninfo import (
    CNINFO_QUERY_URL,
    CNINFO_SZSE_STOCK_URL,
    CNINFO_TOP_SEARCH_URL,
    CninfoDownloader,
    clean_announcement_title,
    extract_report_year,
    import_local_pdfs,
    infer_report_metadata_from_filename,
    load_manifest,
    select_latest_announcement,
    validate_pdf_file,
)
from finqa.models import BusinessModel, ReportType


def _make_sample_pdf_bytes(num_pages: int = 3) -> bytes:
    doc = pymupdf.open()
    for i in range(num_pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Sample Financial Report Page {i + 1}")
    data = doc.tobytes()
    doc.close()
    return data


def test_clean_title_and_extract_report_year() -> None:
    assert clean_announcement_title("<em>2025</em>年年度报告 ") == "2025年年度报告"

    assert extract_report_year("2025年年度报告", ReportType.ANNUAL) == 2025
    assert extract_report_year("2025年年度报告（更新后）", ReportType.ANNUAL) == 2025
    assert extract_report_year("2025年年度报告摘要", ReportType.ANNUAL) is None
    assert extract_report_year("2025年年度报告（英文版）", ReportType.ANNUAL) is None
    assert extract_report_year("2025年年度报告更正公告", ReportType.ANNUAL) is None
    assert extract_report_year("2025年半年度报告", ReportType.ANNUAL) is None
    assert extract_report_year("2025年第一季度报告", ReportType.ANNUAL) is None

    assert extract_report_year("2026年半年度报告", ReportType.SEMI_ANNUAL) == 2026
    assert extract_report_year("2026年半年度报告全文", ReportType.SEMI_ANNUAL) == 2026
    assert extract_report_year("2026年半年度报告摘要", ReportType.SEMI_ANNUAL) is None
    assert extract_report_year("2025年年度报告", ReportType.SEMI_ANNUAL) is None


def test_select_latest_announcement_prefers_latest_year_and_updated_edition() -> None:
    announcements = [
        {
            "announcementTitle": "2025年年度报告摘要",
            "adjunctUrl": "finalpage/2026-04-20/summary.PDF",
            "adjunctType": "PDF",
            "announcementTime": 1776643200000,
        },
        {
            "announcementTitle": "2024年年度报告",
            "adjunctUrl": "finalpage/2025-04-22/2024.PDF",
            "adjunctType": "PDF",
            "announcementTime": 1745280000000,
        },
        {
            "announcementTitle": "2025年年度报告",
            "adjunctUrl": "finalpage/2026-04-20/2025_v1.PDF",
            "adjunctType": "PDF",
            "announcementTime": 1776643200000,
        },
        {
            "announcementTitle": "2025年年度报告（更新后）",
            "adjunctUrl": "finalpage/2026-04-25/2025_v2.PDF",
            "adjunctType": "PDF",
            "announcementTime": 1777075200000,
        },
        {
            "announcementTitle": "2026年年度报告",
            "adjunctUrl": "finalpage/2027-04-20/not_a_pdf.html",
            "adjunctType": "HTML",
            "announcementTime": 1808179200000,
        },
    ]

    picked = select_latest_announcement(announcements, ReportType.ANNUAL)
    assert picked is not None
    assert picked.report_year == 2025
    assert picked.is_updated is True
    assert picked.adjunct_url.endswith("2025_v2.PDF")


def test_downloader_end_to_end_with_mock_http(tmp_path: Path) -> None:
    sample_pdf = _make_sample_pdf_bytes(num_pages=6)
    anker = get_company("300866")
    assert anker is not None
    download_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal download_calls
        url = str(request.url)
        if url == CNINFO_SZSE_STOCK_URL:
            return httpx.Response(
                200,
                json={"stockList": [{"code": "300866", "orgId": "9900039991"}]},
            )
        if url == CNINFO_QUERY_URL:
            body = request.content.decode("utf-8")
            if "category_ndbg_szsh" in body:
                return httpx.Response(
                    200,
                    json={
                        "announcements": [
                            {
                                "announcementTitle": "2025年年度报告",
                                "adjunctUrl": "finalpage/2026-04-22/anker_2025.PDF",
                                "adjunctType": "PDF",
                                "announcementTime": 1776816000000,
                            }
                        ]
                    },
                )
            if "category_bndbg_szsh" in body:
                return httpx.Response(
                    200,
                    json={
                        "announcements": [
                            {
                                "announcementTitle": "2026年半年度报告",
                                "adjunctUrl": "finalpage/2026-08-26/anker_2026h1.PDF",
                                "adjunctType": "PDF",
                                "announcementTime": 1787702400000,
                            }
                        ]
                    },
                )
        if url.endswith(".PDF"):
            download_calls += 1
            return httpx.Response(200, content=sample_pdf)
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    pdfs_dir = tmp_path / "pdfs"
    manifest_path = pdfs_dir / "manifest.json"

    with CninfoDownloader(client=client, request_delay=0.0) as dl:
        records, errors = dl.download_all(
            pdfs_dir,
            manifest_path,
            companies=[anker],
            min_pages=5,
        )
        assert errors == []
        assert len(records) == 2
        assert download_calls == 2

        # Second run without force should reuse existing valid PDFs without re-downloading.
        records2, errors2 = dl.download_all(
            pdfs_dir,
            manifest_path,
            companies=[anker],
            min_pages=5,
        )
        assert errors2 == []
        assert len(records2) == 2
        assert download_calls == 2

    loaded = load_manifest(manifest_path)
    assert len(loaded) == 2
    assert {r.report_period for r in loaded} == {"2025年报", "2026半年报"}
    assert all(r.business_model == BusinessModel.OWN_BRAND for r in loaded)
    assert all(r.page_count == 6 for r in loaded)


def test_resolve_org_id_fallback_to_top_search() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == CNINFO_SZSE_STOCK_URL:
            return httpx.Response(500)
        if url == CNINFO_TOP_SEARCH_URL:
            return httpx.Response(
                200,
                json=[{"code": "002315", "orgId": "gssz0002315"}],
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with CninfoDownloader(client=client, request_delay=0.0) as dl:
        assert dl.resolve_org_id("002315") == "gssz0002315"


def test_validate_pdf_rejects_corrupt_file(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.pdf"
    bad_file.write_bytes(b"<html>not a pdf</html>")
    with pytest.raises(ValueError, match="Invalid PDF header"):
        validate_pdf_file(bad_file)


def test_infer_and_import_local_pdfs(tmp_path: Path) -> None:
    meta1 = infer_report_metadata_from_filename("300866_安克创新_2025_annual.pdf")
    assert meta1 is not None
    assert meta1[0].name == "安克创新"
    assert meta1[1] == 2025
    assert meta1[2] == ReportType.ANNUAL

    meta2 = infer_report_metadata_from_filename("焦点科技2026年半年度报告.pdf")
    assert meta2 is not None
    assert meta2[0].stock_code == "002315"
    assert meta2[1] == 2026
    assert meta2[2] == ReportType.SEMI_ANNUAL

    assert infer_report_metadata_from_filename("random_notes.pdf") is None

    pdf_bytes = _make_sample_pdf_bytes(num_pages=2)
    (tmp_path / "300729_乐歌股份_2025_annual.pdf").write_bytes(pdf_bytes)
    (tmp_path / "300729_乐歌股份_2026_semi_annual.pdf").write_bytes(pdf_bytes)
    manifest_path = tmp_path / "manifest.json"

    records = import_local_pdfs(tmp_path, manifest_path, min_pages=1)
    assert len(records) == 2
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(raw) == 2
    assert {r["report_period"] for r in raw} == {"2025年报", "2026半年报"}


def test_real_manifest_if_present_is_valid_and_portable() -> None:
    manifest_path = Path(__file__).resolve().parent.parent / "data" / "pdfs" / "manifest.json"
    if not manifest_path.is_file():
        return
    records = load_manifest(manifest_path)
    assert len(records) == 20
    assert len({r.stock_code for r in records}) == 10
    assert sum(1 for r in records if r.report_type == ReportType.ANNUAL) == 10
    assert sum(1 for r in records if r.report_type == ReportType.SEMI_ANNUAL) == 10
    for r in records:
        assert r.file_path.startswith("data/pdfs/"), f"Non-portable path: {r.file_path}"
        assert r.page_count is not None and r.page_count >= 50

