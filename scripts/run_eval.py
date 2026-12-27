"""CLI tool to execute retrieval ablation or end-to-end judged evaluation benchmarks."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from finqa.config import load_settings
from finqa.eval.judge import LLMJudge
from finqa.eval.metrics import (
    attribute_record,
    compute_retrieval_metrics,
    run_retrieval_eval,
    summarize_judged_records,
    summarize_retrieval_records,
)
from finqa.eval.pricing import estimate_cost_rmb
from finqa.eval.runner import load_questions, run_evaluation, save_eval_outputs
from finqa.rag.qa_engine import OpenAICompatibleLLMClient, create_qa_engine_from_settings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FinQA retrieval or end-to-end evaluation benchmark.")
    parser.add_argument("--questions", type=Path, default=None, help="Optional custom questions JSON path.")
    parser.add_argument("--preset", type=str, default="v2_full", help="Pipeline preset (v1, v2_full, vector_only, etc.).")
    parser.add_argument("--model", type=str, default=None, help="Override LLM model name.")
    parser.add_argument("--thinking", action="store_true", help="Enable deep thinking mode.")
    parser.add_argument("--run-name", type=str, default=None, help="Output subdirectory under data/eval_outputs/.")
    parser.add_argument("--retrieval-only", action="store_true", help="Run retrieval ablation only (zero LLM calls).")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--per-company-k", type=int, default=2)
    parser.add_argument("--judge-model", type=str, default="qwen-max", help="LLM judge model name.")
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM judge step.")
    parser.add_argument("--ids", nargs="*", default=None, help="Optional subset of question IDs.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = load_settings()
    questions = load_questions(args.questions)
    if args.ids:
        wanted = set(args.ids)
        questions = [q for q in questions if q.id in wanted]

    llm_model = args.model or settings.llm_model
    default_name = f"{args.preset}_{'retrieval' if args.retrieval_only else llm_model}"
    if args.thinking and not args.retrieval_only:
        default_name += "_thinking"
    run_name = args.run_name or default_name
    out_dir = settings.eval_outputs_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()

    def _log(msg: str) -> None:
        print(f"[{time.perf_counter() - t0:6.1f}s] {msg}", flush=True)

    engine = create_qa_engine_from_settings(settings, preset=args.preset, llm_model=llm_model)

    if args.retrieval_only:
        ret_records = run_retrieval_eval(
            engine,
            questions,
            top_k=args.top_k,
            per_company_k=args.per_company_k,
            on_progress=_log,
        )
        summary = summarize_retrieval_records(ret_records)
        summary["run_name"] = run_name
        summary["preset"] = args.preset
        summary["top_k"] = args.top_k
        summary["per_company_k"] = args.per_company_k

        ret_path = out_dir / "retrieval_eval.json"
        sum_path = out_dir / "summary.json"
        ret_path.write_text(
            json.dumps(
                {
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "run_name": run_name,
                    "preset": args.preset,
                    "top_k": args.top_k,
                    "per_company_k": args.per_company_k,
                    "records": [r.model_dump(mode="json") for r in ret_records],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        ov = summary["overall"]
        print(
            f"\nRetrieval eval complete [{run_name}]! {len(ret_records)} questions | "
            f"hit_any={ov['hit_any_rate']} | avg_recall={ov['avg_evidence_recall']} | "
            f"purity={ov['avg_period_purity']}"
        )
        print(f"  JSON   : {ret_path}")
        print(f"  Summary: {sum_path}")
        return 0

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
        out_dir,
        llm_model=llm_model,
        embedding_model=settings.embedding_model,
    )

    gen_prompt = sum((r.response.usage.prompt_tokens if r.response.usage else 0) for r in records)
    gen_comp = sum((r.response.usage.completion_tokens if r.response.usage else 0) for r in records)
    gen_cost = estimate_cost_rmb(llm_model, gen_prompt, gen_comp)
    print(
        f"\nQA run complete [{run_name}]! {len(records)} questions | "
        f"model={llm_model} | tokens={gen_prompt + gen_comp:,} (in={gen_prompt:,}, out={gen_comp:,}) | "
        f"est_cost=¥{gen_cost:.4f}"
    )
    print(f"  Raw JSON: {json_path}")
    print(f"  Report  : {md_path}")

    if args.no_judge:
        return 0

    judge_llm = OpenAICompatibleLLMClient(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=args.judge_model,
        temperature=0.0,
        max_tokens=512,
        default_enable_thinking=False,
    )
    judge = LLMJudge(judge_llm, db_path=settings.index_dir / "chunks.db")

    judged_items: list[dict] = []
    j_prompt, j_comp = 0, 0
    for idx, rec in enumerate(records, start=1):
        _log(f"[{idx}/{len(records)}] Judging {rec.question.id} with {args.judge_model}...")
        rmetrics = compute_retrieval_metrics(rec.question, rec.response.citations)
        verdict = judge.evaluate(rec.question, rec.response.answer)
        j_prompt += verdict.usage.prompt_tokens
        j_comp += verdict.usage.completion_tokens
        vdict = verdict.model_dump(mode="json")
        attr = attribute_record(rec.question, vdict, rmetrics)
        judged_items.append(
            {
                "question": rec.question.model_dump(mode="json"),
                "response": rec.response.model_dump(mode="json"),
                "retrieval_metrics": rmetrics.model_dump(mode="json"),
                "judge": vdict,
                "attribution": attr,
            }
        )

    summary = summarize_judged_records(judged_items, model_name=llm_model)
    judge_cost = estimate_cost_rmb(args.judge_model, j_prompt, j_comp)
    summary["run_name"] = run_name
    summary["preset"] = args.preset
    summary["enable_thinking"] = args.thinking
    summary["judge_model"] = args.judge_model
    summary["judge_usage"] = {
        "prompt_tokens": j_prompt,
        "completion_tokens": j_comp,
        "total_tokens": j_prompt + j_comp,
        "estimated_cost_rmb": judge_cost,
    }

    judged_path = out_dir / "eval_judged.json"
    summary_path = out_dir / "summary.json"
    judged_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "run_name": run_name,
                "preset": args.preset,
                "llm_model": llm_model,
                "judge_model": args.judge_model,
                "records": judged_items,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    ov = summary["overall"]
    print(
        f"Judge complete [{args.judge_model}]! PASS={ov['pass_count']}/{ov['count']} ({ov['pass_rate']*100:.1f}%) | "
        f"score_acc={ov['score_acc']*100:.1f}% | judge_tokens={j_prompt + j_comp:,} | judge_cost=¥{judge_cost:.4f}"
    )
    print(f"  Judged : {judged_path}")
    print(f"  Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
