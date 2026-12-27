"""CLI script to extract Section 2 main financial metrics into SQLite financial_metrics table."""

from __future__ import annotations

import argparse
from pathlib import Path

from finqa.config import load_settings
from finqa.index.metrics import MetricsStore, build_metrics_table


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build structured financial_metrics table from chunks.db.")
    parser.add_argument("--db", type=Path, default=None, help="Path to chunks.db (defaults to settings.index_dir/chunks.db).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    db_path = args.db or (load_settings().index_dir / "chunks.db")
    count = build_metrics_table(db_path)
    store = MetricsStore(db_path)
    rev_rows = store.query(metrics=["revenue"])
    np_rows = store.query(metrics=["net_profit"])
    print(f"Built financial_metrics in {db_path}: {count} total rows")
    print(f"  revenue rows   : {len(rev_rows)}")
    print(f"  net_profit rows: {len(np_rows)}")
    for r in rev_rows:
        val_yi = r.value_yuan / 1e8 if r.value_yuan is not None else 0.0
        yoy = f"{r.yoy_pct:+.2f}%" if r.yoy_pct is not None else "N/A"
        print(f"  - {r.company:4s} | {r.report_period:8s} | rev={val_yi:7.2f}亿 | yoy={yoy:>8s} | p.{r.page}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
