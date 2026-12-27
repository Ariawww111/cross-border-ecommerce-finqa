"""Batch evaluation runner for the 10-question benchmark suite."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Callable, Literal, Sequence

from pydantic import BaseModel, Field

from finqa.models import QARequest, QAResponse


DEFAULT_QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"


class GoldEvidence(BaseModel):
    """Gold-standard evidence anchor verified directly against chunks.db."""

    company: str
    report_type: Literal["annual", "semi_annual"]
    pages: list[int] = Field(default_factory=list)
    note: str = ""


class EvalQuestion(BaseModel):
    """Single evaluation benchmark question with provenance expectations."""

    id: str
    source: str = "user"
    group: str = ""
    split: Literal["dev", "test"] = "dev"
    category: str
    is_panoramic: bool = False
    expect_refusal: bool = False
    expected_report_type: str = "all"
    target_models: list[str] = Field(default_factory=list)
    target_companies: list[str] = Field(default_factory=list)
    question: str
    expected_key_points: list[str] = Field(default_factory=list)
    gold_evidence: list[GoldEvidence] = Field(default_factory=list)


class EvalRecord(BaseModel):
    """Execution output for a single evaluation question."""

    question: EvalQuestion
    response: QAResponse
    recalled_companies: list[str] = Field(default_factory=list)
    target_company_coverage: str = ""
    cited_count: int = 0
    recalled_count: int = 0


def load_questions(path: Path | None = None) -> list[EvalQuestion]:
    target = path or DEFAULT_QUESTIONS_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    return [EvalQuestion.model_validate(item) for item in raw]


def run_evaluation(
    engine,
    questions: Sequence[EvalQuestion],
    *,
    top_k: int = 8,
    per_company_k: int = 2,
    enable_thinking: bool = False,
    on_progress: Callable[[str], None] | None = None,
) -> list[EvalRecord]:
    """Run all evaluation questions sequentially through QAEngine and collect detailed records."""
    records: list[EvalRecord] = []
    total = len(questions)

    for idx, q in enumerate(questions, start=1):
        if on_progress:
            on_progress(f"[{idx}/{total}] Running {q.id} ({q.category}): {q.question}")

        req = QARequest(
            question=q.question,
            top_k=top_k,
            per_company_k=per_company_k,
            enable_thinking=enable_thinking,
        )
        resp: QAResponse = engine.answer(req)

        recalled_companies: list[str] = []
        for c in resp.citations:
            if c.company not in recalled_companies:
                recalled_companies.append(c.company)

        target_set = set(q.target_companies)
        hit_targets = [c for c in q.target_companies if c in set(recalled_companies)]
        coverage = f"{len(hit_targets)}/{len(target_set)}" if target_set else "N/A"
        cited_count = sum(1 for c in resp.citations if c.cited)

        records.append(
            EvalRecord(
                question=q,
                response=resp,
                recalled_companies=recalled_companies,
                target_company_coverage=coverage,
                cited_count=cited_count,
                recalled_count=len(resp.citations),
            )
        )
        if on_progress:
            tok = resp.usage.total_tokens if resp.usage else 0
            on_progress(
                f"  -> mode={resp.mode.value} report={resp.resolved_report_type} "
                f"recalled={len(resp.citations)} cited={cited_count} "
                f"coverage={coverage} tokens={tok} latency={resp.latency_ms}ms"
            )

    return records


def save_eval_outputs(
    records: Sequence[EvalRecord],
    output_dir: Path,
    *,
    llm_model: str = "",
    embedding_model: str = "",
) -> tuple[Path, Path]:
    """Persist raw JSON records and a human-readable Markdown report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "eval_raw.json"
    md_path = output_dir / "eval_report.md"

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "llm_model": llm_model,
        "embedding_model": embedding_model,
        "total_questions": len(records),
        "records": [r.model_dump(mode="json") for r in records],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_eval_markdown(records, llm_model=llm_model), encoding="utf-8")
    return json_path, md_path


def render_eval_markdown(records: Sequence[EvalRecord], *, llm_model: str = "") -> str:
    """Render a detailed per-question Markdown log showing recalled chunks and answers."""
    total_tokens = sum((r.response.usage.total_tokens if r.response.usage else 0) for r in records)
    total_latency_s = sum(r.response.latency_ms for r in records) / 1000.0

    lines: list[str] = [
        "# 10 题自动评测原始运行日志",
        "",
        f"- 题目总数：{len(records)}（全景/跨公司题：{sum(1 for r in records if r.question.is_panoramic)}）",
        f"- 问答模型：`{llm_model or 'qwen3.8-flash'}` | 合计 Token：{total_tokens:,} | 总耗时：{total_latency_s:.1f}s",
        "",
        "## 跑批总览",
        "",
        "| 题号 | 类别 | 路由模式 | 解析报告期 | 目标公司覆盖 | 引用/召回 | Token | 耗时 |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | ---: | ---: |",
    ]
    for r in records:
        tok = r.response.usage.total_tokens if r.response.usage else 0
        lines.append(
            f"| {r.question.id} | {r.question.category} | `{r.response.mode.value}` | "
            f"`{r.response.resolved_report_type}` | {r.target_company_coverage} | "
            f"{r.cited_count}/{r.recalled_count} | {tok:,} | {r.response.latency_ms / 1000:.1f}s |"
        )

    for r in records:
        q = r.question
        resp = r.response
        lines.extend(
            [
                "",
                "---",
                "",
                f"## {q.id}：{q.question}",
                "",
                f"- **类别**：{q.category} | **模式标签**：{', '.join(q.target_models)} | "
                f"**路由**：`{resp.mode.value}` / `{resp.resolved_report_type}` | **目标覆盖**：{r.target_company_coverage}",
                "",
                "### 召回块明细",
                "",
                "| 编号 | 引用 | 公司 | 模式标签 | 报告期 | 章节 | 页码 | 类型 | Vec | BM25 | RRF |",
                "| :---: | :---: | :--- | :---: | :---: | :--- | :---: | :---: | ---: | ---: | ---: |",
            ]
        )
        for c in resp.citations:
            page_str = f"p.{c.page_start}" if c.page_start == c.page_end else f"p.{c.page_start}-{c.page_end}"
            lines.append(
                f"| [{c.index}] | {'✓' if c.cited else ''} | {c.company} | {c.business_model.value} | "
                f"{c.report_period} | {c.section} | {page_str} | {c.chunk_type.value} | "
                f"{c.scores.vec_score:.3f} | {c.scores.bm25_score:.1f} | {c.scores.rrf_score:.4f} |"
            )

        lines.extend(
            [
                "",
                "### 模型回答",
                "",
                resp.answer,
                "",
            ]
        )

    return "\n".join(lines)
