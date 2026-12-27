"""Re-score an existing eval_raw.json (including legacy V1 10-question JSON) using LLMJudge."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from finqa.config import load_settings
from finqa.eval.judge import LLMJudge
from finqa.eval.metrics import attribute_record, compute_retrieval_metrics, summarize_judged_records
from finqa.eval.pricing import estimate_cost_rmb
from finqa.eval.runner import EvalQuestion, load_questions
from finqa.rag.qa_engine import OpenAICompatibleLLMClient


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Judge an existing eval_raw.json file.")
    parser.add_argument("raw_json", type=Path, help="Path to eval_raw.json.")
    parser.add_argument("--judge-model", type=str, default="qwen-max")
    parser.add_argument("--questions", type=Path, default=None, help="Question bank to backfill gold evidence.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to raw_json parent).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = load_settings()
    raw_payload = json.loads(args.raw_json.read_text(encoding="utf-8"))
    bank = {q.id: q for q in load_questions(args.questions)}

    judge_llm = OpenAICompatibleLLMClient(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=args.judge_model,
        temperature=0.0,
        max_tokens=512,
        default_enable_thinking=False,
    )
    judge = LLMJudge(judge_llm, db_path=settings.index_dir / "chunks.db")

    records = raw_payload.get("records", [])
    llm_model = str(raw_payload.get("llm_model", settings.llm_model))
    out_dir = args.out_dir or args.raw_json.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    judged_items: list[dict] = []
    j_prompt, j_comp = 0, 0

    for idx, rec in enumerate(records, start=1):
        q_raw = dict(rec["question"])
        qid = q_raw["id"]
        if qid in bank:
            q_obj = bank[qid]
        else:
            q_obj = EvalQuestion.model_validate(q_raw)

        resp = rec["response"]
        citations = resp.get("citations", [])
        rmetrics = compute_retrieval_metrics(q_obj, citations)
        print(f"[{time.perf_counter() - t0:6.1f}s] [{idx}/{len(records)}] Judging {qid}...", flush=True)
        verdict = judge.evaluate(q_obj, str(resp.get("answer", "")))
        j_prompt += verdict.usage.prompt_tokens
        j_comp += verdict.usage.completion_tokens
        vdict = verdict.model_dump(mode="json")
        attr = attribute_record(q_obj, vdict, rmetrics)

        judged_items.append(
            {
                "question": q_obj.model_dump(mode="json"),
                "response": resp,
                "retrieval_metrics": rmetrics.model_dump(mode="json"),
                "judge": vdict,
                "attribution": attr,
            }
        )

    summary = summarize_judged_records(judged_items, model_name=llm_model)
    judge_cost = estimate_cost_rmb(args.judge_model, j_prompt, j_comp)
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
                "source_raw": str(args.raw_json),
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
        f"\nRe-judging complete! PASS={ov['pass_count']}/{ov['count']} ({ov['pass_rate']*100:.1f}%) | "
        f"score_acc={ov['score_acc']*100:.1f}% | judge_tokens={j_prompt + j_comp:,} | judge_cost=¥{judge_cost:.4f}"
    )
    for item in judged_items:
        q = item["question"]
        j = item["judge"]
        print(f"  {q['id']} | verdict={j['verdict']:7s} | attr={item['attribution']:18s} | {j['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
