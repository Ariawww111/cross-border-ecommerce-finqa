"""CNINFO (巨潮资讯) annual and semi-annual report downloader and manifest manager."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Iterable, Sequence

import pymupdf
import httpx

from finqa.config import COMPANIES, REPO_ROOT, get_company
from finqa.models import CompanyInfo, ReportRecord, ReportType


CNINFO_SZSE_STOCK_URL = "http://www.cninfo.com.cn/new/data/szse_stock.json"
CNINFO_TOP_SEARCH_URL = "http://www.cninfo.com.cn/new/information/topSearch/query"
CNINFO_QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_STATIC_BASE_URL = "https://static.cninfo.com.cn"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Referer": "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search",
    "Origin": "http://www.cninfo.com.cn",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

EXCLUDE_TITLE_KEYWORDS: tuple[str, ...] = (
    "摘要",
    "英文",
    "english",
    "更正",
    "补充",
    "提示性",
    "取消",
    "已取消",
    "审计报告",
    "审阅报告",
    "财务报告",
    "财务报表",
    "业绩预告",
    "业绩快报",
    "说明",
    "核查",
    "问询",
    "关于",
    "董事会",
    "监事会",
    "决议",
    "保荐",
    "独立董事",
    "内部控制",
    "社会责任",
    "可持续发展",
    "esg",
    "募集资金",
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_ANNUAL_YEAR_RE = re.compile(r"(20\d{2})\s*年\s*(?:年度报告|年报)")
_SEMI_ANNUAL_YEAR_RE = re.compile(r"(20\d{2})\s*年\s*(?:半年度报告|半年报|中报)")
_GENERIC_YEAR_RE = re.compile(r"(20\d{2})")


@dataclass(frozen=True)
class AnnouncementCandidate:
    """Normalized CNINFO announcement item eligible for download."""

    title: str
    report_type: ReportType
    report_year: int
    adjunct_url: str
    announcement_time_ms: int
    is_updated: bool = False

    @property
    def download_url(self) -> str:
        rel = self.adjunct_url.lstrip("/")
        return f"{CNINFO_STATIC_BASE_URL}/{rel}"

    @property
    def announcement_time_iso(self) -> str:
        if self.announcement_time_ms <= 0:
            return ""
        dt = datetime.fromtimestamp(self.announcement_time_ms / 1000.0, tz=timezone.utc)
        return dt.strftime("%Y-%m-%d")


def clean_announcement_title(raw_title: str) -> str:
    """Strip highlight HTML tags and normalize whitespace."""
    no_tags = _HTML_TAG_RE.sub("", raw_title or "")
    return re.sub(r"\s+", "", no_tags).strip()


def _is_excluded_title(title: str) -> bool:
    lowered = title.lower()
    return any(keyword in lowered for keyword in EXCLUDE_TITLE_KEYWORDS)


def extract_report_year(title: str, report_type: ReportType) -> int | None:
    """Extract report year from a CNINFO announcement title if it matches report_type."""
    cleaned = clean_announcement_title(title)
    if _is_excluded_title(cleaned):
        return None

    if report_type == ReportType.ANNUAL:
        if "半年度" in cleaned or "半年报" in cleaned or "季度" in cleaned:
            return None
        match = _ANNUAL_YEAR_RE.search(cleaned)
        return int(match.group(1)) if match else None

    if "季度" in cleaned:
        return None
    match = _SEMI_ANNUAL_YEAR_RE.search(cleaned)
    return int(match.group(1)) if match else None


def select_latest_announcement(
    announcements: Sequence[dict],
    report_type: ReportType,
    *,
    max_year: int | None = None,
) -> AnnouncementCandidate | None:
    """Select the latest full annual or semi-annual report PDF from CNINFO records."""
    candidates: list[AnnouncementCandidate] = []
    for item in announcements:
        raw_title = str(item.get("announcementTitle") or "")
        adjunct_url = str(item.get("adjunctUrl") or "").strip()
        adjunct_type = str(item.get("adjunctType") or "").upper()
        if not adjunct_url:
            continue
        if adjunct_type and adjunct_type != "PDF" and not adjunct_url.lower().endswith(".pdf"):
            continue
        if not adjunct_url.lower().endswith(".pdf"):
            continue

        cleaned_title = clean_announcement_title(raw_title)
        report_year = extract_report_year(cleaned_title, report_type)
        if report_year is None:
            continue
        if max_year is not None and report_year > max_year:
            continue

        ann_time = int(item.get("announcementTime") or 0)
        is_updated = any(tag in cleaned_title for tag in ("更新后", "修订版", "修订稿"))
        candidates.append(
            AnnouncementCandidate(
                title=cleaned_title,
                report_type=report_type,
                report_year=report_year,
                adjunct_url=adjunct_url,
                announcement_time_ms=ann_time,
                is_updated=is_updated,
            )
        )

    if not candidates:
        return None

    # Prefer: latest report year -> latest announcement timestamp -> updated edition -> explicit 全文.
    candidates.sort(
        key=lambda c: (
            c.report_year,
            c.announcement_time_ms,
            1 if c.is_updated else 0,
            1 if "全文" in c.title else 0,
        ),
        reverse=True,
    )
    return candidates[0]


def _to_portable_path(path: Path) -> str:
    """Return a POSIX relative path if path is under REPO_ROOT, else str(path)."""
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def build_report_filename(company: CompanyInfo, report_year: int, report_type: ReportType) -> str:
    return f"{company.stock_code}_{company.name}_{report_year}_{report_type.value}.pdf"


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_pdf_file(path: Path, *, min_pages: int = 1) -> int:
    """Validate PDF header and readability using PyMuPDF; return page count."""
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"PDF file missing or empty: {path}")

    with path.open("rb") as f:
        header = f.read(5)
    if header != b"%PDF-":
        raise ValueError(f"Invalid PDF header in {path}: {header!r}")

    with pymupdf.open(path) as doc:
        page_count = doc.page_count
    if page_count < min_pages:
        raise ValueError(
            f"PDF page count too low ({page_count} < {min_pages}) in {path}"
        )
    return page_count


def save_manifest(records: Sequence[ReportRecord], manifest_path: Path) -> None:
    """Persist manifest records sorted by (stock_code, report_type)."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        records,
        key=lambda r: (r.stock_code, 0 if r.report_type == ReportType.ANNUAL else 1),
    )
    payload = [r.model_dump(mode="json") for r in ordered]
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_manifest(manifest_path: Path) -> list[ReportRecord]:
    """Load ReportRecord entries from manifest.json."""
    if not manifest_path.is_file():
        return []
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [ReportRecord.model_validate(item) for item in raw]


def infer_report_metadata_from_filename(
    filename: str,
) -> tuple[CompanyInfo, int, ReportType] | None:
    """Infer (company, report_year, report_type) from a locally placed PDF filename."""
    stem = Path(filename).stem
    company: CompanyInfo | None = None

    code_match = re.search(r"(?<!\d)(\d{6})(?!\d)", stem)
    if code_match:
        company = get_company(code_match.group(1))
    if company is None:
        for candidate in COMPANIES:
            if candidate.name in stem:
                company = candidate
                break
    if company is None:
        return None

    year_match = _GENERIC_YEAR_RE.search(stem)
    if not year_match:
        return None
    report_year = int(year_match.group(1))

    lowered = stem.lower()
    if any(token in lowered for token in ("semi_annual", "semi-annual", "半年度", "半年报", "中报")):
        report_type = ReportType.SEMI_ANNUAL
    elif any(token in lowered for token in ("annual", "年度报告", "年报")):
        report_type = ReportType.ANNUAL
    else:
        return None

    return company, report_year, report_type


def import_local_pdfs(
    pdfs_dir: Path,
    manifest_path: Path | None = None,
    *,
    min_pages: int = 1,
) -> list[ReportRecord]:
    """Scan a local directory of PDFs and generate/update manifest records."""
    records_by_key: dict[tuple[str, ReportType], ReportRecord] = {}
    for pdf_path in sorted(pdfs_dir.glob("*.pdf")):
        inferred = infer_report_metadata_from_filename(pdf_path.name)
        if inferred is None:
            continue
        company, report_year, report_type = inferred
        page_count = validate_pdf_file(pdf_path, min_pages=min_pages)
        record = ReportRecord(
            company=company.name,
            stock_code=company.stock_code,
            business_model=company.business_model,
            report_type=report_type,
            report_year=report_year,
            title=f"{company.name}{report_year}{'年年度报告' if report_type == ReportType.ANNUAL else '年半年度报告'}",
            file_path=_to_portable_path(pdf_path),
            sha256=compute_sha256(pdf_path),
            page_count=page_count,
        )
        key = (company.stock_code, report_type)
        existing = records_by_key.get(key)
        if existing is None or record.report_year > existing.report_year:
            records_by_key[key] = record

    records = list(records_by_key.values())
    if manifest_path is not None:
        save_manifest(records, manifest_path)
    return records


class CninfoDownloader:
    """HTTP client for locating and downloading CNINFO annual/semi-annual reports."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        *,
        timeout: float = 60.0,
        request_delay: float = 0.25,
        max_retries: int = 3,
    ) -> None:
        self._owns_client = client is None
        self.client = client or httpx.Client(
            headers=DEFAULT_HEADERS,
            timeout=timeout,
            follow_redirects=True,
        )
        self.request_delay = request_delay
        self.max_retries = max_retries
        self._org_id_cache: dict[str, str] = {}

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "CninfoDownloader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _load_szse_org_ids(self) -> None:
        if self._org_id_cache:
            return
        try:
            resp = self.client.get(CNINFO_SZSE_STOCK_URL)
            resp.raise_for_status()
            data = resp.json()
            for item in data.get("stockList", []):
                code = str(item.get("code") or "").strip()
                org_id = str(item.get("orgId") or "").strip()
                if code and org_id:
                    self._org_id_cache[code] = org_id
        except Exception:
            # Fallback to per-stock topSearch lookup when bulk json fails.
            return

    def resolve_org_id(self, stock_code: str) -> str:
        """Resolve CNINFO orgId for a 6-digit A-share stock code."""
        self._load_szse_org_ids()
        if stock_code in self._org_id_cache:
            return self._org_id_cache[stock_code]

        resp = self.client.post(
            CNINFO_TOP_SEARCH_URL,
            data={"keyWord": stock_code, "maxNum": "10"},
        )
        resp.raise_for_status()
        items = resp.json()
        if isinstance(items, list):
            for item in items:
                if str(item.get("code") or "").strip() == stock_code:
                    org_id = str(item.get("orgId") or "").strip()
                    if org_id:
                        self._org_id_cache[stock_code] = org_id
                        return org_id
        raise RuntimeError(f"Unable to resolve CNINFO orgId for stock_code={stock_code}")

    def query_announcements(
        self,
        company: CompanyInfo,
        report_type: ReportType,
        *,
        page_size: int = 30,
    ) -> list[dict]:
        """Query CNINFO historical announcements for a single company and report type."""
        org_id = self.resolve_org_id(company.stock_code)
        column = "szse" if company.exchange == "SZSE" else "sse"
        payload = {
            "stock": f"{company.stock_code},{org_id}",
            "tabName": "fulltext",
            "pageSize": str(page_size),
            "pageNum": "1",
            "column": column,
            "category": report_type.cninfo_category,
            "plate": "",
            "seDate": "",
            "searchkey": "",
            "secid": "",
            "sortName": "",
            "sortType": "",
            "isHLtitle": "true",
        }
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self.client.post(CNINFO_QUERY_URL, data=payload)
                resp.raise_for_status()
                body = resp.json()
                announcements = body.get("announcements") or []
                return list(announcements)
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(
            f"CNINFO query failed for {company.name} ({report_type.value}): {last_err}"
        )

    def download_pdf(self, url: str, target_path: Path, *, min_pages: int = 1) -> tuple[str, int]:
        """Download a PDF file atomically, verify it with PyMuPDF, and return (sha256, page_count)."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(".pdf.part")
        last_err: Exception | None = None

        urls_to_try = [url]
        if url.startswith("https://"):
            urls_to_try.append("http://" + url.removeprefix("https://"))

        for attempt in range(self.max_retries):
            candidate_url = urls_to_try[min(attempt, len(urls_to_try) - 1)]
            try:
                with self.client.stream("GET", candidate_url) as resp:
                    resp.raise_for_status()
                    with tmp_path.open("wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 64):
                            if chunk:
                                f.write(chunk)
                page_count = validate_pdf_file(tmp_path, min_pages=min_pages)
                sha256 = compute_sha256(tmp_path)
                tmp_path.replace(target_path)
                return sha256, page_count
            except Exception as exc:
                last_err = exc
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                if attempt + 1 < self.max_retries:
                    time.sleep(0.8 * (attempt + 1))

        raise RuntimeError(f"Failed to download valid PDF from {url}: {last_err}")

    def fetch_report(
        self,
        company: CompanyInfo,
        report_type: ReportType,
        pdfs_dir: Path,
        *,
        force: bool = False,
        min_pages: int = 5,
    ) -> ReportRecord:
        """Find and download the latest annual or semi-annual report for one company."""
        announcements = self.query_announcements(company, report_type)
        candidate = select_latest_announcement(announcements, report_type)
        if candidate is None:
            raise RuntimeError(
                f"No matching {report_type.label_zh} found on CNINFO for {company.name} ({company.stock_code})"
            )

        filename = build_report_filename(company, candidate.report_year, report_type)
        target_path = pdfs_dir / filename

        if target_path.is_file() and not force:
            try:
                page_count = validate_pdf_file(target_path, min_pages=min_pages)
                sha256 = compute_sha256(target_path)
            except ValueError:
                sha256, page_count = self.download_pdf(
                    candidate.download_url, target_path, min_pages=min_pages
                )
        else:
            sha256, page_count = self.download_pdf(
                candidate.download_url, target_path, min_pages=min_pages
            )

        if self.request_delay > 0:
            time.sleep(self.request_delay)

        return ReportRecord(
            company=company.name,
            stock_code=company.stock_code,
            business_model=company.business_model,
            report_type=report_type,
            report_year=candidate.report_year,
            title=candidate.title,
            announcement_time=candidate.announcement_time_iso or None,
            source_url=candidate.download_url,
            file_path=_to_portable_path(target_path),
            sha256=sha256,
            page_count=page_count,
        )

    def download_all(
        self,
        pdfs_dir: Path,
        manifest_path: Path,
        *,
        companies: Iterable[CompanyInfo] = COMPANIES,
        report_types: Sequence[ReportType] = (ReportType.ANNUAL, ReportType.SEMI_ANNUAL),
        force: bool = False,
        min_pages: int = 5,
    ) -> tuple[list[ReportRecord], list[str]]:
        """Download reports for all companies and persist manifest.json."""
        existing = {(r.stock_code, r.report_type): r for r in load_manifest(manifest_path)}
        errors: list[str] = []

        for company in companies:
            for report_type in report_types:
                try:
                    record = self.fetch_report(
                        company,
                        report_type,
                        pdfs_dir,
                        force=force,
                        min_pages=min_pages,
                    )
                    existing[(company.stock_code, report_type)] = record
                    save_manifest(list(existing.values()), manifest_path)
                except Exception as exc:
                    errors.append(f"{company.name}({company.stock_code}) {report_type.label_zh}: {exc}")

        records = list(existing.values())
        save_manifest(records, manifest_path)
        return records, errors
