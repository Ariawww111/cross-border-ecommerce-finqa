"""CLI tool to build hybrid Vector (DashScope async/sync) + jieba BM25 index."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from finqa.config import load_settings
from finqa.index.builder import build_index_from_settings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build local SQLite + NumPy vector + jieba BM25 hybrid index."
    )
    parser.add_argument(
        "--companies",
        nargs="*",
        default=None,
        help="Optional subset of company names or stock codes.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on total chunks (useful for small-sample verification).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional custom output directory (defaults to DATA_DIR/index).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable embedding cache and recompute vectors.",
    )
    parser.add_argument(
        "--resume-task",
        nargs="*",
        default=None,
        help="Optional in-flight DashScope task IDs as batch_idx=task_id (e.g. 0=abc123).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = load_settings()
    t0 = time.perf_counter()

    def _log(msg: str) -> None:
        print(f"[{time.perf_counter() - t0:6.1f}s] {msg}", flush=True)

    _log(
        f"Config: doc_embedding={settings.embedding_model}, "
        f"query_embedding={settings.effective_query_embedding_model}, "
        f"async={settings.is_async_embedding}"
    )

    existing_task_ids: dict[int, str] = {}
    if args.resume_task:
        for pair in args.resume_task:
            if "=" in pair:
                k, v = pair.split("=", 1)
                existing_task_ids[int(k)] = v.strip()

    report = build_index_from_settings(
        settings,
        companies=args.companies,
        limit=args.limit,
        output_dir=args.output_dir,
        use_cache=not args.no_cache,
        on_progress=_log,
        existing_task_ids=existing_task_ids or None,
    )

    elapsed = time.perf_counter() - t0
    print("\n=== Hybrid Index Build Summary ===")
    print(f"Index Dir         : {report.index_dir}")
    print(f"Document Model    : {report.embedding_model}")
    print(f"Query Model       : {report.query_embedding_model}")
    print(f"Total Chunks      : {report.total_chunks} (table: {report.table_chunks})")
    print(f"Vector Dimensions : {report.dimensions}")
    print(f"Cache Hits / New  : {report.cached_hits} / {report.newly_embedded}")
    print(f"Embedding Tokens  : {report.embedding_tokens:,}")
    print(f"Elapsed           : {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
