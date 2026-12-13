"""CLI tool to execute the 10-question benchmark evaluation suite."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from finqa.config import load_settings
from finqa.eval.runner import load_questions, run_evaluation, save_eval_outputs
from finqa.rag.qa_engine import create_qa_engine_from_settings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the 10-question FinQA evaluation benchmark.")
    parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="Optional custom questions JSON path (defaults to src/finqa/eval/questions.json).",
    )
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--per-company-k", type=int, default=2)
    parser.add_argument("--thinking", action="store_true", help="Enable deep thinking mode.")
    parser.add_argument("--ids", nargs="*", default=None, help="Optional subset of question IDs (e.g. Q01 Q05).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = load_settings()
    questions = load_questions(args.questions)
    if args.ids:
        wanted = set(args.ids)
        questions = [q for q in questions if q.id in wanted]

    t0 = time.perf_counter()

    def _log(msg: str) -> None:
        print(f"[{time.perf_counter() - t0:6.1f}s] {msg}", flush=True)

    engine = create_qa_engine_from_settings(settings)
    records = run_evaluation(
        engine,
        questions,
        top_k=args.top_k,
        per_company_k=args.per_company_k,
        enable_thinking=args.thinking,
        on_progress=_log,
    )
    json_path, md_path = save_eval_outputs(
        records,
        settings.eval_outputs_dir,
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model,
    )
    total_tokens = sum((r.response.usage.total_tokens if r.response.usage else 0) for r in records)
    print(f"\nEvaluation complete! {len(records)} questions | total_tokens={total_tokens:,}")
    print(f"  JSON: {json_path}")
    print(f"  MD  : {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
