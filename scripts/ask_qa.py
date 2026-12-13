"""CLI tool to test a single grounded QA query and print citations + token usage."""

from __future__ import annotations

import argparse

from finqa.config import load_settings
from finqa.models import BusinessModel, QARequest
from finqa.rag.qa_engine import create_qa_engine_from_settings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask a single financial report QA question.")
    parser.add_argument("question", help="User question in Chinese or English.")
    parser.add_argument(
        "--report-type",
        choices=["auto", "all", "annual", "semi_annual"],
        default="auto",
    )
    parser.add_argument("--companies", nargs="*", default=None)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--per-company-k", type=int, default=2)
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable model deep thinking mode (default: disabled).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = load_settings()
    engine = create_qa_engine_from_settings(settings)

    req = QARequest(
        question=args.question,
        companies=args.companies,
        business_models=[BusinessModel(m) for m in args.models] if args.models else None,
        report_type=args.report_type,
        top_k=args.top_k,
        per_company_k=args.per_company_k,
        enable_thinking=args.thinking,
    )
    resp = engine.answer(req)

    print(f"=== Route: mode={resp.mode.value} | report_type={resp.resolved_report_type} ===")
    print(f"Detected companies: {resp.detected_companies} | models: {[m.value for m in resp.detected_models]}")
    print("\n=== Answer ===")
    print(resp.answer)
    print(f"\n=== Citations ({sum(1 for c in resp.citations if c.cited)}/{len(resp.citations)} cited) ===")
    for c in resp.citations:
        mark = "*" if c.cited else " "
        print(
            f"  [{c.index}]{mark} {c.company}({c.business_model.value}) | {c.report_period} | "
            f"{c.section} | p.{c.page_start}-{c.page_end} | {c.chunk_type.value} | "
            f"vec={c.scores.vec_score:.3f} bm25={c.scores.bm25_score:.2f} rrf={c.scores.rrf_score:.4f}"
        )
    if resp.usage:
        print(
            f"\n=== Token Usage (LLM: {settings.llm_model}) ===\n"
            f"prompt_tokens={resp.usage.prompt_tokens:,} | "
            f"completion_tokens={resp.usage.completion_tokens:,} | "
            f"total_tokens={resp.usage.total_tokens:,} | latency={resp.latency_ms}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
