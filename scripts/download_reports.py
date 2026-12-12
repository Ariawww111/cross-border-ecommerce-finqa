"""CLI tool to download latest annual & semi-annual reports from CNINFO."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from finqa.config import COMPANIES, get_company, load_settings
from finqa.ingest.cninfo import CninfoDownloader, import_local_pdfs
from finqa.models import ReportType


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download 10 cross-border e-commerce companies' latest annual & semi-annual reports."
    )
    parser.add_argument(
        "--companies",
        nargs="*",
        default=None,
        help="Optional subset of company names or stock codes to download.",
    )
    parser.add_argument(
        "--report-types",
        nargs="+",
        choices=["annual", "semi_annual"],
        default=["annual", "semi_annual"],
        help="Report types to download (default: both annual and semi_annual).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download PDFs even if already present and valid locally.",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Scan a local directory of PDFs instead of fetching from CNINFO.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = load_settings()

    if args.local_dir is not None:
        records = import_local_pdfs(args.local_dir, settings.manifest_path)
        print(f"Imported {len(records)} local reports into {settings.manifest_path}")
        for r in sorted(records, key=lambda x: (x.stock_code, x.report_type.value)):
            print(
                f"  - {r.stock_code} {r.company} [{r.business_model.value}] "
                f"{r.report_period}: {r.page_count} pages"
            )
        return 0

    if args.companies:
        selected = []
        for ident in args.companies:
            info = get_company(ident)
            if info is None:
                print(f"Unknown company identifier: {ident}", file=sys.stderr)
                return 2
            selected.append(info)
    else:
        selected = list(COMPANIES)

    report_types = [ReportType(rt) for rt in args.report_types]

    with CninfoDownloader() as downloader:
        records, errors = downloader.download_all(
            settings.pdfs_dir,
            settings.manifest_path,
            companies=selected,
            report_types=report_types,
            force=args.force,
        )

    print(f"Manifest saved to {settings.manifest_path} ({len(records)} total reports):")
    for r in sorted(records, key=lambda x: (x.stock_code, x.report_type.value)):
        print(
            f"  [OK] {r.stock_code} {r.company} ({r.business_model.value}) "
            f"| {r.report_period} | {r.page_count}p | {r.title}"
        )

    if errors:
        print(f"\nEncountered {len(errors)} errors:", file=sys.stderr)
        for err in errors:
            print(f"  [ERR] {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
