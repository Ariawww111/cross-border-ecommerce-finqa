"""CLI tool to parse downloaded financial report PDFs into structured JSONL chunks."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
import sys
import time

from finqa.config import REPO_ROOT, get_company, load_settings
from finqa.ingest.chunker import chunk_parsed_blocks, save_chunks_jsonl
from finqa.ingest.cninfo import load_manifest
from finqa.ingest.pdf_parser import parse_pdf_to_blocks
from finqa.models import ChunkType, ReportRecord, ReportType


@dataclass(frozen=True)
class ParseStat:
    stock_code: str
    company: str
    business_model: str
    report_type: str
    report_period: str
    page_count: int
    total_chunks: int
    table_chunks: int
    elapsed_s: float
    output_path: str

    @property
    def table_ratio_pct(self) -> float:
        return (self.table_chunks / self.total_chunks * 100.0) if self.total_chunks else 0.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse financial report PDFs into metadata-enriched text & table chunks."
    )
    parser.add_argument(
        "--companies",
        nargs="*",
        default=None,
        help="Optional subset of company names or stock codes to parse.",
    )
    parser.add_argument(
        "--report-types",
        nargs="+",
        choices=["annual", "semi_annual"],
        default=["annual", "semi_annual"],
        help="Report types to parse (default: both annual and semi_annual).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Optional page cap per PDF for fast debugging.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel worker processes (default: 1).",
    )
    return parser.parse_args(argv)


def _resolve_pdf_path(record: ReportRecord) -> Path:
    p = Path(record.file_path)
    return p if p.is_absolute() else (REPO_ROOT / p)


def parse_single_report(
    record_json: str,
    parsed_dir_str: str,
    max_pages: int | None = None,
) -> ParseStat:
    """Worker-safe function to parse one PDF report into JSONL chunks."""
    t0 = time.perf_counter()
    rec = ReportRecord.model_validate_json(record_json)
    pdf_path = _resolve_pdf_path(rec)
    blocks = parse_pdf_to_blocks(pdf_path, max_pages=max_pages)
    chunks = chunk_parsed_blocks(blocks, rec)
    out_name = f"{rec.stock_code}_{rec.company}_{rec.report_year}_{rec.report_type.value}.jsonl"
    out_path = Path(parsed_dir_str) / out_name
    save_chunks_jsonl(chunks, out_path)

    n_total = len(chunks)
    n_table = sum(1 for c in chunks if c.chunk_type == ChunkType.TABLE)
    return ParseStat(
        stock_code=rec.stock_code,
        company=rec.company,
        business_model=rec.business_model.value,
        report_type=rec.report_type.value,
        report_period=rec.report_period,
        page_count=rec.page_count or 0,
        total_chunks=n_total,
        table_chunks=n_table,
        elapsed_s=time.perf_counter() - t0,
        output_path=str(out_path),
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = load_settings()
    records = load_manifest(settings.manifest_path)
    if not records:
        print(f"No manifest found at {settings.manifest_path}", file=sys.stderr)
        return 1

    allowed_codes: set[str] | None = None
    if args.companies:
        allowed_codes = set()
        for ident in args.companies:
            info = get_company(ident)
            if info is None:
                print(f"Unknown company identifier: {ident}", file=sys.stderr)
                return 2
            allowed_codes.add(info.stock_code)

    allowed_types = {ReportType(rt) for rt in args.report_types}
    selected = [
        r
        for r in records
        if (allowed_codes is None or r.stock_code in allowed_codes)
        and r.report_type in allowed_types
    ]

    t_all = time.perf_counter()
    workers = max(1, min(args.workers, len(selected))) if selected else 1
    stats: list[ParseStat] = []

    if workers == 1:
        for rec in selected:
            stats.append(
                parse_single_report(
                    rec.model_dump_json(),
                    str(settings.parsed_dir),
                    args.max_pages,
                )
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    parse_single_report,
                    rec.model_dump_json(),
                    str(settings.parsed_dir),
                    args.max_pages,
                )
                for rec in selected
            ]
            for fut in as_completed(futures):
                stats.append(fut.result())

    stats.sort(key=lambda s: (s.stock_code, 0 if s.report_type == "annual" else 1))

    print(
        f"{'股票代码':<8} {'公司':<8} {'模式标签':<10} {'报告期':<10} "
        f"{'页数':>5} {'总块数':>6} {'表格块':>6} {'表格占比':>8} {'耗时':>7}"
    )
    print("-" * 82)
    total_chunks = 0
    total_table_chunks = 0
    for s in stats:
        total_chunks += s.total_chunks
        total_table_chunks += s.table_chunks
        print(
            f"{s.stock_code:<8} {s.company:<8} {s.business_model:<10} "
            f"{s.report_period:<10} {s.page_count:>5} {s.total_chunks:>6} "
            f"{s.table_chunks:>6} {s.table_ratio_pct:>7.1f}% {s.elapsed_s:>6.1f}s"
        )

    print("-" * 82)
    overall_ratio = (total_table_chunks / total_chunks * 100.0) if total_chunks else 0.0
    print(
        f"合计 {len(stats)} 份报告 | 总块数: {total_chunks} | 表格块: {total_table_chunks} "
        f"({overall_ratio:.1f}%) | 总耗时: {time.perf_counter() - t_all:.1f}s (workers={workers})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
