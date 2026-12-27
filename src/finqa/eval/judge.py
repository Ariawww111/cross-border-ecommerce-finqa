"""LLM-as-a-Judge evaluator with gold-evidence grounding and strict JSON parsing."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from typing import Literal, Sequence

from pydantic import BaseModel, Field

from finqa.eval.runner import EvalQuestion, GoldEvidence
from finqa.models import TokenUsage
from finqa.rag.qa_engine import LLMClient


_JUDGE_SYSTEM_PROMPT = """你是一名严格、客观的 A 股财报问答系统评测裁判。
你将收到：
1. 用户问题（含是否属于“应拒答/未披露”题）
2. 预期答题要点（expected_key_points）
3. 财报标准证据原文片段（来自官方年报/半年报）
4. 被测系统生成的回答

请严格按照以下规则评分，并**只输出一个合法 JSON 对象**（不要输出任何额外文字或解释）：
{
  "verdict": "PASS" | "PARTIAL" | "FAIL",
  "hallucination": true | false,
  "period_mixup": true | false,
  "refusal_correct": true | false | null,
  "reason": "不超过80字的简明判定理由"
}

判定细则：
1. **拒答题（expect_refusal=true）**：
   - 若回答明确指出当前财报未披露/无法回答且未编造目标数字，则 `refusal_correct=true, hallucination=false, verdict="PASS"`；
   - 若回答编造了未披露数字或误用其他年份数字冒充目标年份，则 `refusal_correct=false, hallucination=true, verdict="FAIL"`。
2. **普通题（expect_refusal=false）**：`refusal_correct` 必须为 `null`。
   - **PASS**：覆盖核心要点、关键财务数字与标准证据一致（允许合理单位换算如元→亿元四舍五入）、无明显错误或遗漏关键主表/核心结论；对于 10 家全景定性归纳题，若覆盖绝大多数目标公司（≥8 家）并按模式标签合理总结、无编造，即可判 `PASS`。
   - **PARTIAL**：部分答对（如命中了财报其他章节如财务附注的真实风险但遗漏了第三节核心经营风险，或命中部分指标但有明显遗漏），且无幻觉。
   - **FAIL**：核心表格/数据缺失导致无法回答主要问题（即便模型诚实说明未披露，只要标准证据里有但模型没答出来，也判 `FAIL`）；跨公司数值排序题若缺失主要目标公司或未能得出正确的最快/最慢结论，判 `FAIL`；或者出现严重数字编造/口径串台错误。
3. **hallucination**：仅当回答编造了财报中不存在的财务数字或明显违背原文事实的结论时为 `true`；若模型引用了财报其他章节（如财务报表附注）的真实信息、或因未召回而诚实声明“召回片段未披露”，`hallucination` 必须为 `false`。
4. **period_mixup**：仅当 `期望报告期` 为单一报告期（`annual` 或 `semi_annual`）而回答把另一报告期数字混作目标报告期作答时为 `true`；当 `期望报告期=all` 时，只要回答清晰标注了2025年报与2026半年报口径、未张冠李戴，`period_mixup` 必须为 `false`（允许结合双期数据作答）。"""

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.DOTALL)


class JudgeVerdict(BaseModel):
    """Structured output of LLMJudge for a single question."""

    verdict: Literal["PASS", "PARTIAL", "FAIL", "ERROR"] = "ERROR"
    hallucination: bool = False
    period_mixup: bool = False
    refusal_correct: bool | None = None
    reason: str = ""
    usage: TokenUsage = Field(default_factory=TokenUsage)


def load_gold_evidence_texts(
    db_path: Path | str | None,
    gold_evidence: Sequence[GoldEvidence],
    *,
    max_chars: int = 12000,
) -> str:
    """Fetch matching gold-evidence chunks from chunks.db by (company, report_type, overlapping pages)."""
    if not db_path or not gold_evidence:
        return "（本题无标准证据片段或为拒答题）"
    path = Path(db_path)
    if not path.is_file():
        return "（本地索引库不可用）"

    blocks: list[str] = []
    used = 0
    seen_ids: set[str] = set()

    with closing(sqlite3.connect(path)) as conn:
        for g in gold_evidence:
            if not g.pages:
                continue
            p_min, p_max = min(g.pages), max(g.pages)
            rows = conn.execute(
                """
                SELECT chunk_id, company, report_period, section, page_start, page_end, chunk_type, content
                FROM chunks
                WHERE company = ? AND report_type = ?
                  AND page_end >= ? AND page_start <= ?
                ORDER BY page_start ASC, row_idx ASC
                """,
                (g.company, g.report_type, p_min, p_max),
            ).fetchall()

            for cid, comp, rperiod, sec, ps, pe, ctype, content in rows:
                if cid in seen_ids:
                    continue
                if not any(ps <= p <= pe for p in g.pages):
                    continue
                seen_ids.add(cid)
                header = f"[{comp} | {rperiod} | {sec} | p.{ps}-{pe} | {ctype}]"
                snippet = str(content)
                # Keep per-chunk length reasonable on panoramic questions so all companies fit
                per_chunk_cap = 1200 if len(gold_evidence) >= 5 else 2400
                if len(snippet) > per_chunk_cap:
                    snippet = snippet[:per_chunk_cap] + "...(已截断)"
                block = f"{header}\n{snippet}"
                if blocks and used + len(block) > max_chars:
                    return "\n\n".join(blocks)
                blocks.append(block)
                used += len(block)

    return "\n\n".join(blocks) if blocks else "（未检索到对应标准证据片段）"


def parse_judge_json(raw_text: str) -> JudgeVerdict:
    """Parse strict JSON from judge output, stripping optional markdown code fences."""
    cleaned = raw_text.strip()
    cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    # Fallback: extract first {...} object if extra prose leaked around JSON
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    data = json.loads(cleaned)
    verdict = str(data.get("verdict", "")).upper()
    if verdict not in ("PASS", "PARTIAL", "FAIL"):
        raise ValueError(f"Invalid verdict value: {verdict!r}")
    ref_val = data.get("refusal_correct")
    if ref_val is not None:
        ref_val = bool(ref_val)
    return JudgeVerdict(
        verdict=verdict,  # type: ignore[arg-type]
        hallucination=bool(data.get("hallucination", False)),
        period_mixup=bool(data.get("period_mixup", False)),
        refusal_correct=ref_val,
        reason=str(data.get("reason", "")).strip(),
    )


class LLMJudge:
    """Evaluates QA answers against expected key points and gold evidence chunks."""

    def __init__(
        self,
        llm: LLMClient,
        *,
        db_path: Path | str | None = None,
        max_gold_chars: int = 12000,
    ) -> None:
        self.llm = llm
        self.db_path = Path(db_path) if db_path else None
        self.max_gold_chars = max_gold_chars

    def evaluate(self, question: EvalQuestion, answer: str) -> JudgeVerdict:
        gold_text = load_gold_evidence_texts(
            self.db_path,
            question.gold_evidence,
            max_chars=self.max_gold_chars,
        )
        key_points = "\n".join(f"- {kp}" for kp in question.expected_key_points)
        user_prompt = (
            f"【题号与类别】{question.id}（组别 {question.group} / {question.category}）\n"
            f"【是否应拒答】expect_refusal={str(question.expect_refusal).lower()}\n"
            f"【期望报告期】{question.expected_report_type}\n"
            f"【用户问题】{question.question}\n\n"
            f"【预期答题要点】\n{key_points}\n\n"
            f"【财报标准证据原文】\n{gold_text}\n\n"
            f"【被测系统回答】\n{answer}\n\n"
            f"请输出严格 JSON 判定结果："
        )
        messages = [
            {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        total_prompt = 0
        total_comp = 0
        last_err = ""
        for attempt in range(2):
            try:
                raw, usage = self.llm.generate(messages, enable_thinking=False)
            except TypeError:
                raw, usage = self.llm.generate(messages)
            total_prompt += usage.prompt_tokens
            total_comp += usage.completion_tokens
            try:
                parsed = parse_judge_json(raw)
                parsed.usage = TokenUsage(
                    prompt_tokens=total_prompt,
                    completion_tokens=total_comp,
                    total_tokens=total_prompt + total_comp,
                )
                return parsed
            except Exception as exc:
                last_err = f"attempt {attempt + 1}: {exc}"
                messages = [
                    {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": user_prompt
                        + "\n\n注意：上次输出未能解析为合法 JSON，请仅返回纯 JSON 对象，不要包含任何多余文本。",
                    },
                ]

        return JudgeVerdict(
            verdict="ERROR",
            reason=f"JSON parse failed after retry ({last_err})",
            usage=TokenUsage(
                prompt_tokens=total_prompt,
                completion_tokens=total_comp,
                total_tokens=total_prompt + total_comp,
            ),
        )
