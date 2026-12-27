"""Unit tests for M6 evaluation question bank and batch runner."""

from __future__ import annotations

import json
from pathlib import Path

from finqa.eval.runner import load_questions, render_eval_markdown, run_evaluation, save_eval_outputs
from finqa.models import (
    BusinessModel,
    ChunkType,
    CitationItem,
    QARequest,
    QAResponse,
    ReportType,
    RetrievalMode,
    RetrievalScores,
    TokenUsage,
)


class _FakeQAEngine:
    def answer(self, request: QARequest) -> QAResponse:
        return QAResponse(
            answer=f"模拟回答：{request.question} [1]。",
            mode=RetrievalMode.SINGLE_COMPANY,
            resolved_report_type="annual",
            detected_companies=["致欧科技"],
            detected_models=[BusinessModel.OWN_BRAND],
            citations=[
                CitationItem(
                    index=1,
                    chunk_id="301376_2025_annual_p020_c0001",
                    company="致欧科技",
                    stock_code="301376",
                    business_model=BusinessModel.OWN_BRAND,
                    report_type=ReportType.ANNUAL,
                    report_year=2025,
                    report_period="2025年报",
                    section="第三节 管理层讨论与分析",
                    page_start=20,
                    page_end=20,
                    chunk_type=ChunkType.TABLE,
                    content="| 地区 | 营收占比 |\n| --- | --- |\n| 欧洲 | 60% |",
                    cited=True,
                    scores=RetrievalScores(vec_score=0.81, bm25_score=32.5, rrf_score=0.032),
                )
            ],
            enable_thinking=request.enable_thinking,
            usage=TokenUsage(prompt_tokens=1000, completion_tokens=150, total_tokens=1150),
            latency_ms=1200,
        )


def test_questions_bank_meets_assignment_requirements() -> None:
    questions = load_questions()
    assert len(questions) == 40
    assert len({q.id for q in questions}) == 40

    panoramic = [q for q in questions if q.is_panoramic]
    assert len(panoramic) >= 5, "Must include at least 5 cross-company panoramic questions"

    # Verify dev/test split and all 7 groups (A-G)
    dev_qs = [q for q in questions if q.split == "dev"]
    test_qs = [q for q in questions if q.split == "test"]
    assert len(dev_qs) == 10
    assert len(test_qs) == 30
    assert {q.group for q in questions} == {"A", "B", "C", "D", "E", "F", "G"}

    # Verify refusal questions and gold evidence completeness
    refusal_ids = {q.id for q in questions if q.expect_refusal}
    assert refusal_ids == {"Q07", "C28", "C29", "C30"}
    for q in questions:
        if not q.expect_refusal:
            assert len(q.gold_evidence) >= 1, f"{q.id} missing gold_evidence"

    # Verify C14 exact wording and all 7 original user-specified questions are preserved verbatim
    by_id = {q.id: q for q in questions}
    assert by_id["C14"].question == "赛维时代年报中提到了什么体系？面临的主要经营风险有哪些？"

    q_texts = {q.question for q in questions}
    for expected in [
        "致欧科技 2025 年分地区收入结构是怎样的，欧洲占多少？",
        "华凯易佰的收入主要来自哪些平台？",
        "跨境通年报里提到的主要风险有哪些？",
        "乐歌股份海外仓业务面临什么风险？",
        "10 家公司 2025 年营收增速谁最快、谁最慢，按模式标签看有什么规律？",
        "自有品牌类和平台型卖家类，毛利率水平有什么系统性差异？",
        "安克创新 2027 年预计营收多少？",
    ]:
        assert expected in q_texts, f"Missing user question: {expected}"

    # Verify all 4 business models appear across the benchmark
    covered_models = {m for q in questions for m in q.target_models}
    assert covered_models == {bm.value for bm in BusinessModel}


def test_eval_runner_executes_and_saves_reports(tmp_path: Path) -> None:
    questions = load_questions()[:2]
    records = run_evaluation(_FakeQAEngine(), questions, enable_thinking=False)
    assert len(records) == 2
    assert records[0].cited_count == 1
    assert records[0].recalled_count == 1
    assert records[0].target_company_coverage == "1/1"

    json_path, md_path = save_eval_outputs(
        records,
        tmp_path,
        llm_model="qwen3.8-flash",
        embedding_model="text-embedding-async-v2",
    )
    assert json_path.is_file()
    assert md_path.is_file()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["total_questions"] == 2
    md_text = render_eval_markdown(records, llm_model="qwen3.8-flash")
    assert "Q01" in md_text and "Q02" in md_text
    assert "致欧科技" in md_text


def test_deliverable_eval_summary_and_details_docs() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    summary_path = repo_root / "docs" / "EVAL_SUMMARY.md"
    details_path = repo_root / "docs" / "EVAL_DETAILS.md"

    assert summary_path.is_file(), "Missing one-page conclusion docs/EVAL_SUMMARY.md"
    assert details_path.is_file(), "Missing per-question audit docs/EVAL_DETAILS.md"

    summary_text = summary_path.read_text(encoding="utf-8")
    details_text = details_path.read_text(encoding="utf-8")

    # Summary must cover all 10 questions, all 4 business model tags, and core conclusions
    for i in range(1, 11):
        qid = f"Q{i:02d}"
        assert qid in summary_text, f"EVAL_SUMMARY missing {qid}"
        assert qid in details_text, f"EVAL_DETAILS missing {qid}"

    for bm in BusinessModel:
        assert bm.value in summary_text, f"EVAL_SUMMARY missing model tag: {bm.value}"

    for keyword in ("哪类题答得好", "哪类题翻车", "PASS", "FAIL_RETRIEVAL"):
        assert keyword in summary_text, f"EVAL_SUMMARY missing section/tag: {keyword}"

