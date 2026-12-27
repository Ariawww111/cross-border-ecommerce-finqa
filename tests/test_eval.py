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


def test_evidence_hit_recall_and_retrieval_only_eval() -> None:
    from finqa.eval.metrics import compute_retrieval_metrics, evidence_hit, run_retrieval_eval
    from finqa.eval.runner import EvalQuestion, GoldEvidence
    from finqa.models import DocumentChunk, RetrievedChunk
    from finqa.rag.router import RoutingPlan

    gold = GoldEvidence(company="致欧科技", report_type="annual", pages=[24, 25])
    cit_hit = CitationItem(
        index=1,
        chunk_id="c1",
        company="致欧科技",
        stock_code="301376",
        business_model=BusinessModel.OWN_BRAND,
        report_type=ReportType.ANNUAL,
        report_year=2025,
        report_period="2025年报",
        section="第三节",
        page_start=25,
        page_end=26,
        chunk_type=ChunkType.TABLE,
        content="table",
        cited=True,
        scores=RetrievalScores(),
    )
    cit_miss = cit_hit.model_copy(update={"page_start": 10, "page_end": 10})
    assert evidence_hit(cit_hit, gold) is True
    assert evidence_hit(cit_miss, gold) is False

    q = EvalQuestion(
        id="T1",
        group="A",
        split="dev",
        category="表格直查",
        expected_report_type="annual",
        target_companies=["致欧科技"],
        question="致欧科技2025分地区",
        gold_evidence=[gold],
    )
    m = compute_retrieval_metrics(q, [cit_hit, cit_miss])
    assert m.evidence_recall == 1.0
    assert m.hit_any is True
    assert m.period_purity == 1.0
    assert m.target_company_coverage_ratio == 1.0

    class _RetrievalOnlyEngine:
        def __init__(self) -> None:
            self.llm_called = False

        def retrieve_only(self, request: QARequest):
            plan = RoutingPlan(
                mode=RetrievalMode.SINGLE_COMPANY,
                target_companies=["致欧科技"],
                detected_companies=["致欧科技"],
                detected_models=[BusinessModel.OWN_BRAND],
                resolved_report_type="annual",
                top_k=8,
                per_company_k=8,
            )
            chunk = DocumentChunk(
                chunk_id="c1",
                company="致欧科技",
                stock_code="301376",
                business_model=BusinessModel.OWN_BRAND,
                report_type=ReportType.ANNUAL,
                report_year=2025,
                report_title="致欧科技2025年报",
                section="第三节",
                page_start=25,
                page_end=25,
                chunk_type=ChunkType.TABLE,
                content="欧洲 56.81亿",
            )
            return plan, [RetrievedChunk(chunk=chunk, scores=RetrievalScores())], {"preset": "v2_full"}

    eng = _RetrievalOnlyEngine()
    recs = run_retrieval_eval(eng, [q])
    assert len(recs) == 1
    assert eng.llm_called is False
    assert recs[0].metrics.evidence_recall == 1.0


def test_llm_judge_parsing_retry_attribution_and_compare(tmp_path: Path) -> None:
    import sys
    from finqa.eval.judge import LLMJudge, parse_judge_json
    from finqa.eval.metrics import RetrievalMetrics, attribute_record, summarize_judged_records
    from finqa.eval.runner import EvalQuestion, GoldEvidence

    # Code-fenced JSON parses cleanly
    fenced = '```json\n{"verdict":"PASS","hallucination":false,"period_mixup":false,"refusal_correct":null,"reason":"准确"}\n```'
    parsed = parse_judge_json(fenced)
    assert parsed.verdict == "PASS"

    # Malformed first response triggers retry and succeeds on second attempt
    class _RetryLLM:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages, *, enable_thinking: bool = False):
            self.calls += 1
            if self.calls == 1:
                return "not valid json at all", TokenUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110)
            return (
                '{"verdict":"PARTIAL","hallucination":false,"period_mixup":false,"refusal_correct":null,"reason":"遗漏一项"}',
                TokenUsage(prompt_tokens=120, completion_tokens=20, total_tokens=140),
            )

    q_norm = EvalQuestion(
        id="Q03",
        group="C",
        split="dev",
        category="风险归纳",
        target_models=["平台型卖家"],
        target_companies=["跨境通"],
        question="跨境通年报风险",
        gold_evidence=[GoldEvidence(company="跨境通", report_type="annual", pages=[24])],
    )
    retry_llm = _RetryLLM()
    judge = LLMJudge(retry_llm)
    v = judge.evaluate(q_norm, "部分风险回答")
    assert retry_llm.calls == 2
    assert v.verdict == "PARTIAL"
    assert v.usage.total_tokens == 250

    # Attribution branches
    q_ref = EvalQuestion(id="Q07", group="G", split="dev", category="拒答", expect_refusal=True, question="2027预测")
    assert attribute_record(q_ref, {"verdict": "PASS", "refusal_correct": True, "hallucination": False}, RetrievalMetrics()) == "PASS"
    assert attribute_record(q_ref, {"verdict": "FAIL", "refusal_correct": False, "hallucination": True}, RetrievalMetrics()) == "FAIL_HALLUCINATION"
    assert attribute_record(q_norm, {"verdict": "FAIL", "hallucination": False, "period_mixup": False}, RetrievalMetrics(evidence_recall=0.0, hit_any=False)) == "FAIL_RETRIEVAL"
    assert attribute_record(q_norm, {"verdict": "FAIL", "hallucination": False, "period_mixup": True}, RetrievalMetrics(evidence_recall=1.0, hit_any=True)) == "FAIL_PERIOD_MIXUP"
    assert attribute_record(q_norm, {"verdict": "FAIL", "hallucination": False, "period_mixup": False}, RetrievalMetrics(evidence_recall=1.0, hit_any=True)) == "FAIL_GENERATION"
    assert attribute_record(q_norm, {"verdict": "PARTIAL", "hallucination": False, "period_mixup": False}, RetrievalMetrics(evidence_recall=1.0, hit_any=True)) == "PARTIAL"

    # Summarize math
    items = [
        {
            "question": q_norm.model_dump(mode="json"),
            "response": {"latency_ms": 1000, "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200}},
            "retrieval_metrics": {"evidence_recall": 1.0, "hit_any": True},
            "judge": {"verdict": "PASS", "hallucination": False, "period_mixup": False, "reason": "ok"},
            "attribution": "PASS",
        },
        {
            "question": q_norm.model_copy(update={"id": "Q02", "group": "B", "split": "test"}).model_dump(mode="json"),
            "response": {"latency_ms": 2000, "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200}},
            "retrieval_metrics": {"evidence_recall": 0.0, "hit_any": False},
            "judge": {"verdict": "FAIL", "hallucination": False, "period_mixup": False, "reason": "miss"},
            "attribution": "FAIL_RETRIEVAL",
        },
    ]
    summary = summarize_judged_records(items, model_name="qwen3.8-flash")
    assert summary["overall"]["pass_rate"] == 0.5
    assert summary["conditional_acc_given_evidence_hit"]["pass_rate"] == 1.0
    assert summary["conditional_acc_given_evidence_hit"]["missed_evidence_rate"] == 0.5

    # Compare runs rendering
    scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
    sys.path.insert(0, str(scripts_dir))
    import compare_runs  # type: ignore[import-not-found]

    for run_name, attr_val in (("run_v1", "FAIL_RETRIEVAL"), ("run_v2", "PASS")):
        rdir = tmp_path / run_name
        rdir.mkdir()
        items_copy = [dict(items[0]), {**items[1], "attribution": attr_val}]
        (rdir / "summary.json").write_text(
            json.dumps(summarize_judged_records(items_copy, model_name="qwen3.8-flash"), ensure_ascii=False),
            encoding="utf-8",
        )
        (rdir / "eval_judged.json").write_text(
            json.dumps({"records": items_copy}, ensure_ascii=False),
            encoding="utf-8",
        )

    md = compare_runs.render_comparison_markdown([tmp_path / "run_v1", tmp_path / "run_v2"])
    assert "run_v1" in md and "run_v2" in md
    assert "Q02" in md and "FAIL_RETRIEVAL" in md and "PASS" in md


def test_deliverable_v2_eval_summary_and_details_docs() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    v2_summary = repo_root / "docs" / "EVAL_V2_SUMMARY.md"
    v2_details = repo_root / "docs" / "EVAL_V2_DETAILS.md"

    assert v2_summary.is_file(), "Missing V2 summary docs/EVAL_V2_SUMMARY.md"
    assert v2_details.is_file(), "Missing V2 details docs/EVAL_V2_DETAILS.md"

    sum_text = v2_summary.read_text(encoding="utf-8")
    det_text = v2_details.read_text(encoding="utf-8")

    for required in ("检索消融", "模型选型", "Rerank", "dev", "test"):
        assert required.lower() in sum_text.lower(), f"EVAL_V2_SUMMARY missing keyword: {required}"

    for grp in ("A 组", "B 组", "C 组", "D 组", "E 组", "F 组", "G 组"):
        assert grp in sum_text, f"EVAL_V2_SUMMARY missing group: {grp}"

    questions = load_questions()
    assert len(questions) == 40
    for q in questions:
        assert q.id in det_text, f"EVAL_V2_DETAILS missing question ID: {q.id}"



