"""Compare two or more evaluation runs and render a Markdown summary & per-question diff table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from finqa.config import load_settings


def _resolve_run_dir(arg: str, base_dir: Path) -> Path:
    p = Path(arg)
    if p.is_dir():
        return p
    candidate = base_dir / arg
    if candidate.is_dir():
        return candidate
    raise FileNotFoundError(f"Run directory not found: {arg} (also checked {candidate})")


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.1f}%"


def render_comparison_markdown(run_dirs: Sequence[Path]) -> str:
    """Render Markdown comparison table + per-question diff across runs."""
    summaries: list[tuple[str, dict]] = []
    judged_maps: list[tuple[str, dict[str, dict]]] = []

    for rdir in run_dirs:
        name = rdir.name
        sum_path = rdir / "summary.json"
        if not sum_path.is_file():
            raise FileNotFoundError(f"Missing summary.json in {rdir}")
        summaries.append((name, json.loads(sum_path.read_text(encoding="utf-8"))))

        jpath = rdir / "eval_judged.json"
        if jpath.is_file():
            jdata = json.loads(jpath.read_text(encoding="utf-8"))
            judged_maps.append((name, {r["question"]["id"]: r for r in jdata.get("records", [])}))

    is_retrieval_only = all("performance" not in s for _, s in summaries)

    lines: list[str] = ["# 评测运行对比报告", ""]
    if is_retrieval_only:
        lines.extend(
            [
                "| Run | Hit@Any | Avg Recall | Period Purity | B组 Recall | C组 Recall | E组 Recall |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for name, s in summaries:
            ov = s.get("overall", {})
            bg = s.get("by_group", {})
            lines.append(
                f"| `{name}` | {_fmt_pct(ov.get('hit_any_rate'))} | {_fmt_pct(ov.get('avg_evidence_recall'))} | "
                f"{_fmt_pct(ov.get('avg_period_purity'))} | "
                f"{_fmt_pct((bg.get('B') or {}).get('avg_evidence_recall'))} | "
                f"{_fmt_pct((bg.get('C') or {}).get('avg_evidence_recall'))} | "
                f"{_fmt_pct((bg.get('E') or {}).get('avg_evidence_recall'))} |"
            )
    else:
        lines.extend(
            [
                "| Run | PASS率 | 得分准确率 | Dev PASS | Test PASS | 证据Recall | 条件PASS率 | 幻觉率 | 串台率 | P90延迟(s) | 预估费用(¥) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |",
            ]
        )
        for name, s in summaries:
            ov = s.get("overall", {})
            sp = s.get("by_split", {})
            cond = s.get("conditional_acc_given_evidence_hit", {})
            saf = s.get("safety", {})
            perf = s.get("performance", {})
            lines.append(
                f"| `{name}` | {_fmt_pct(ov.get('pass_rate'))} | {_fmt_pct(ov.get('score_acc'))} | "
                f"{_fmt_pct((sp.get('dev') or {}).get('pass_rate'))} | "
                f"{_fmt_pct((sp.get('test') or {}).get('pass_rate'))} | "
                f"{_fmt_pct(ov.get('avg_evidence_recall'))} | "
                f"{_fmt_pct(cond.get('pass_rate'))} | "
                f"{_fmt_pct(saf.get('hallucination_rate'))} | "
                f"{_fmt_pct(saf.get('period_mixup_rate'))} | "
                f"{perf.get('p90_latency_ms', 0) / 1000.0:.1f} | "
                f"{perf.get('estimated_cost_rmb', 0):.4f} |"
            )

    if len(judged_maps) >= 2:
        first_name, first_map = judged_maps[0]
        last_name, last_map = judged_maps[-1]
        common_ids = [qid for qid in first_map if qid in last_map]
        diffs = [
            qid
            for qid in common_ids
            if first_map[qid]["attribution"] != last_map[qid]["attribution"]
        ]
        lines.extend(
            [
                "",
                f"## 逐题变化明细（`{first_name}` → `{last_name}`，共 {len(diffs)} 题变化）",
                "",
                f"| 题号 | 组别 | Split | `{first_name}` | `{last_name}` | 变化说明 |",
                "| :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for qid in diffs:
            a = first_map[qid]
            b = last_map[qid]
            lines.append(
                f"| {qid} | {a['question'].get('group', '')} | {a['question'].get('split', '')} | "
                f"`{a['attribution']}` | `{b['attribution']}` | {b['judge'].get('reason', '')} |"
            )

    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare evaluation runs.")
    parser.add_argument("runs", nargs="+", help="Run names under data/eval_outputs/ or directory paths.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output markdown file path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base_dir = load_settings().eval_outputs_dir
    run_dirs = [_resolve_run_dir(r, base_dir) for r in args.runs]
    md = render_comparison_markdown(run_dirs)
    if args.out:
        args.out.write_text(md, encoding="utf-8")
        print(f"Saved comparison to {args.out}")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
