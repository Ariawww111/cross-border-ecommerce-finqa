"""Helper script to search chunks.db for gold evidence annotations without using the retriever."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search chunks.db using SQL LIKE for gold evidence.")
    parser.add_argument("--db", type=Path, default=Path("data/index/chunks.db"))
    parser.add_argument("--company", type=str, default=None)
    parser.add_argument("--report-type", type=str, default=None, choices=["annual", "semi_annual"])
    parser.add_argument("--kw", action="append", default=[], help="Keyword(s) that content must contain (AND).")
    parser.add_argument("--section-like", type=str, default=None)
    parser.add_argument("--chunk-type", type=str, default=None, choices=["text", "table"])
    parser.add_argument("--limit", type=int, default=15)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    conn = sqlite3.connect(args.db)
    clauses: list[str] = []
    params: list[str] = []

    if args.company:
        clauses.append("company = ?")
        params.append(args.company)
    if args.report_type:
        clauses.append("report_type = ?")
        params.append(args.report_type)
    if args.section_like:
        clauses.append("(section LIKE ? OR subsection LIKE ?)")
        params.extend([f"%{args.section_like}%", f"%{args.section_like}%"])
    if args.chunk_type:
        clauses.append("chunk_type = ?")
        params.append(args.chunk_type)
    for kw in args.kw:
        clauses.append("content LIKE ?")
        params.append(f"%{kw}%")

    sql = (
        "SELECT chunk_id, company, report_type, section, subsection, page_start, page_end, chunk_type, "
        "substr(content, 1, 300) FROM chunks"
    )
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY company, report_type, page_start, row_idx LIMIT ?"
    params.append(args.limit)

    rows = conn.execute(sql, params).fetchall()
    print(f"Found {len(rows)} row(s):")
    for r in rows:
        cid, comp, rtype, sec, sub, ps, pe, ctype, snippet = r
        snippet_clean = snippet.replace("\n", " ")
        print(f"- {cid} | {comp} | {rtype} | {sec} / {sub} | p.{ps}-{pe} | {ctype}")
        print(f"  {snippet_clean}")
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
