"""CLI tool to parse downloaded financial report PDFs into structured JSONL chunks."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from finqa.config import REPO_ROOT, get_company, load_settings
from finqa.ingest.chunker import chunk_parsed_blocks, save_chunks_jsonl
from finqa.ingest.cninfo import load_manifest
from finqa.ingest.pdf_parser import parse_pdf_to_blocks
from finqa.models import ChunkType, ReportRecord, ReportType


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
    return parser.parse_args(argv)


def _resolve_pdf_path(record: ReportRecord) -> Path:
    p = Path(record.file_path)
    return p if p.is_absolute() else (REPO_ROOT / p)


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

    total_chunks = 0
    total_table_chunks = 0
    t_all = time.perf_counter()

    print(
        f"{'股票代码':<8} {'公司':<8} {'模式标签':<10} {'报告期':<10} "
        f"{'页数':>5} {'总块数':>6} {'表格块':>6} {'表格占比':>8} {'耗时':>7}"
    )
    print("-" * 82)

    for rec in selected:
        t0 = time.perf_counter()
        pdf_path = _resolve_pdf_path(rec)
        blocks = parse_pdf_to_blocks(pdf_path, max_pages=args.max_pages)
        chunks = chunk_parsed_blocks(blocks, rec)
        out_name = f"{rec.stock_code}_{rec.company}_{rec.report_year}_{rec.report_type.value}.jsonl"
        save_chunks_jsonl(chunks, settings.parsed_dir / out_name)

        n_total = len(chunks)
        n_table = sum(1 for c in chunks if c.chunk_type == ChunkType.TABLE)
        ratio = (n_table / n_total * 100.0) if n_total else 0.0
        elapsed = time.perf_counter() - t0

        total_chunks += n_total
        total_table_chunks += n_table
        print(
            f"{rec.stock_code:<8} {rec.company:<8} {rec.business_model.value:<10} "
            f"{rec.report_period:<10} {rec.page_count or 0:>5} {n_total:>6} "
            f"{n_table:>6} {ratio:>7.1f}% {elapsed:>6.1f}s"
        )

    print("-" * 82)
    overall_ratio = (total_table_chunks / total_chunks * 100.0) if total_chunks else 0.0
    print(
        f"合计 {len(selected)} 份报告 | 总块数: {total_chunks} | 表格块: {total_table_chunks} "
        f"({overall_ratio:.1f}%) | 总耗时: {time.perf_counter() - t_all:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
