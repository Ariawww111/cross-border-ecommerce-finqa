"""Retrieval recall metrics, error attribution, and evaluation run aggregation."""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from pydantic import BaseModel, Field

from finqa.eval.pricing import estimate_cost_rmb, get_model_price
from finqa.eval.runner import EvalQuestion, GoldEvidence
from finqa.models import CitationItem, QARequest


class RetrievalMetrics(BaseModel):
    """Per-question retrieval quality metrics decoupled from LLM generation."""

    evidence_recall: float | None = None
    hit_any: bool | None = None
    hit_gold_count: int = 0
    total_gold_count: int = 0
    period_purity: float | None = None
    target_company_coverage_ratio: float | None = None
    recalled_count: int = 0


class RetrievalEvalRecord(BaseModel):
    """Per-question output of retrieval-only ablation (zero LLM calls)."""

    question: EvalQuestion
    mode: str
    resolved_report_type: str
    metrics: RetrievalMetrics
    recalled_anchors: list[dict[str, Any]] = Field(default_factory=list)
    trace: dict[str, Any] = Field(default_factory=dict)


def evidence_hit(citation: CitationItem | dict[str, Any], gold: GoldEvidence) -> bool:
    """Return True if a citation matches gold company, report_type, and overlaps gold pages."""
    if isinstance(citation, dict):
        comp = str(citation.get("company", ""))
        rtype = str(citation.get("report_type", ""))
        ps = int(citation.get("page_start", 0))
        pe = int(citation.get("page_end", 0))
    else:
        comp = citation.company
        rtype = citation.report_type.value if hasattr(citation.report_type, "value") else str(citation.report_type)
        ps = citation.page_start
        pe = citation.page_end

    if comp != gold.company or rtype != gold.report_type:
        return False
    return any(ps <= p <= pe for p in gold.pages)


def compute_retrieval_metrics(
    question: EvalQuestion,
    citations: Sequence[CitationItem | dict[str, Any]],
) -> RetrievalMetrics:
    """Compute evidence_recall, hit_any, period_purity, and target company coverage."""
    total_gold = len(question.gold_evidence)
    hit_gold = 0
    if total_gold > 0:
        for g in question.gold_evidence:
            if any(evidence_hit(c, g) for c in citations):
                hit_gold += 1
        recall: float | None = round(hit_gold / total_gold, 4)
        hit_any: bool | None = hit_gold > 0
    else:
        recall = None
        hit_any = None

    period_purity: float | None = None
    if question.expected_report_type in ("annual", "semi_annual") and citations:
        matched = 0
        for c in citations:
            rt = c["report_type"] if isinstance(c, dict) else c.report_type.value
            if rt == question.expected_report_type:
                matched += 1
        period_purity = round(matched / len(citations), 4)

    coverage_ratio: float | None = None
    if question.target_companies:
        recalled_comps = {
            (c["company"] if isinstance(c, dict) else c.company) for c in citations
        }
        hits = sum(1 for comp in question.target_companies if comp in recalled_comps)
        coverage_ratio = round(hits / len(question.target_companies), 4)

    return RetrievalMetrics(
        evidence_recall=recall,
        hit_any=hit_any,
        hit_gold_count=hit_gold,
        total_gold_count=total_gold,
        period_purity=period_purity,
        target_company_coverage_ratio=coverage_ratio,
        recalled_count=len(citations),
    )


def run_retrieval_eval(
    engine,
    questions: Sequence[EvalQuestion],
    *,
    top_k: int = 8,
    per_company_k: int = 2,
    on_progress: Callable[[str], None] | None = None,
) -> list[RetrievalEvalRecord]:
    """Run retrieval-only evaluation across questions without calling any LLM."""
    records: list[RetrievalEvalRecord] = []
    total = len(questions)
    for idx, q in enumerate(questions, start=1):
        if on_progress:
            on_progress(f"[{idx}/{total}] Retrieval {q.id} ({q.group}): {q.question[:36]}")
        req = QARequest(question=q.question, top_k=top_k, per_company_k=per_company_k)
        plan, retrieved, trace = engine.retrieve_only(req)
        citations = [
            CitationItem.from_retrieved(index=i, retrieved=item, cited=False)
            for i, item in enumerate(retrieved, start=1)
        ]
        rmetrics = compute_retrieval_metrics(q, citations)
        anchors = [
            {
                "company": c.company,
                "report_type": c.report_type.value,
                "page_start": c.page_start,
                "page_end": c.page_end,
                "section": c.section,
                "chunk_type": c.chunk_type.value,
                "rrf_score": c.scores.rrf_score,
                "prior_weight": c.scores.prior_weight,
            }
            for c in citations
        ]
        records.append(
            RetrievalEvalRecord(
                question=q,
                mode=plan.mode.value,
                resolved_report_type=plan.resolved_report_type,
                metrics=rmetrics,
                recalled_anchors=anchors,
                trace=trace,
            )
        )
    return records


def attribute_record(
    question: EvalQuestion,
    judge_result: dict[str, Any],
    retrieval_metrics: RetrievalMetrics,
) -> str:
    """Assign deterministic root-cause attribution label to a judged record."""
    verdict = str(judge_result.get("verdict", "ERROR")).upper()
    hallucination = bool(judge_result.get("hallucination", False))
    period_mixup = bool(judge_result.get("period_mixup", False))
    refusal_correct = judge_result.get("refusal_correct")

    if verdict == "ERROR":
        return "ERROR"

    if question.expect_refusal:
        if refusal_correct is True and not hallucination:
            return "PASS"
        return "FAIL_HALLUCINATION"

    if verdict == "PASS":
        return "PASS"
    if hallucination:
        return "FAIL_HALLUCINATION"
    if period_mixup:
        return "FAIL_PERIOD_MIXUP"

    recall = retrieval_metrics.evidence_recall
    if recall is not None:
        if question.is_panoramic and recall < 0.5:
            return "FAIL_RETRIEVAL"
        if not question.is_panoramic and recall == 0.0:
            return "FAIL_RETRIEVAL"

    if verdict == "PARTIAL":
        return "PARTIAL"
    return "FAIL_GENERATION"


def _percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(ordered[int(k)])
    return float(ordered[f] * (c - k) + ordered[c] * (k - f))


def _bucket_stats(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {
            "count": 0,
            "pass_rate": 0.0,
            "score_acc": 0.0,
            "avg_evidence_recall": None,
            "hit_any_rate": None,
        }
    passes = sum(1 for x in items if x["attribution"] == "PASS")
    partials = sum(1 for x in items if x["attribution"] == "PARTIAL")
    recalls = [
        x["retrieval_metrics"]["evidence_recall"]
        for x in items
        if x["retrieval_metrics"].get("evidence_recall") is not None
    ]
    hit_anys = [
        1.0 if x["retrieval_metrics"].get("hit_any") else 0.0
        for x in items
        if x["retrieval_metrics"].get("hit_any") is not None
    ]
    return {
        "count": n,
        "pass_count": passes,
        "partial_count": partials,
        "pass_rate": round(passes / n, 4),
        "score_acc": round((passes + 0.5 * partials) / n, 4),
        "avg_evidence_recall": round(sum(recalls) / len(recalls), 4) if recalls else None,
        "hit_any_rate": round(sum(hit_anys) / len(hit_anys), 4) if hit_anys else None,
    }


def summarize_retrieval_records(records: Sequence[RetrievalEvalRecord]) -> dict[str, Any]:
    """Summarize retrieval-only ablation records overall and by group/split."""
    def _agg(subset: Sequence[RetrievalEvalRecord]) -> dict[str, Any]:
        recalls = [r.metrics.evidence_recall for r in subset if r.metrics.evidence_recall is not None]
        hit_anys = [1.0 if r.metrics.hit_any else 0.0 for r in subset if r.metrics.hit_any is not None]
        purities = [r.metrics.period_purity for r in subset if r.metrics.period_purity is not None]
        covs = [
            r.metrics.target_company_coverage_ratio
            for r in subset
            if r.metrics.target_company_coverage_ratio is not None
        ]
        return {
            "count": len(subset),
            "non_refusal_count": len(recalls),
            "hit_any_rate": round(sum(hit_anys) / len(hit_anys), 4) if hit_anys else None,
            "avg_evidence_recall": round(sum(recalls) / len(recalls), 4) if recalls else None,
            "avg_period_purity": round(sum(purities) / len(purities), 4) if purities else None,
            "avg_company_coverage": round(sum(covs) / len(covs), 4) if covs else None,
        }

    by_group: dict[str, Any] = {}
    for g in sorted({r.question.group for r in records if r.question.group}):
        by_group[g] = _agg([r for r in records if r.question.group == g])

    by_split: dict[str, Any] = {}
    for s in ("dev", "test"):
        sub = [r for r in records if r.question.split == s]
        if sub:
            by_split[s] = _agg(sub)

    return {
        "overall": _agg(records),
        "by_group": by_group,
        "by_split": by_split,
    }


def summarize_judged_records(
    items: Sequence[dict[str, Any]],
    *,
    model_name: str = "",
) -> dict[str, Any]:
    """Compute end-to-end summary metrics separating retrieval quality from generation quality."""
    n = len(items)
    if n == 0:
        return {"total": 0}

    overall = _bucket_stats(items)

    # Conditional accuracy given evidence hit vs missed-evidence rate
    non_refusal = [x for x in items if not x["question"].get("expect_refusal", False)]
    evidence_hit_items: list[dict[str, Any]] = []
    evidence_missed_items: list[dict[str, Any]] = []
    for x in non_refusal:
        rm = x["retrieval_metrics"]
        rec = rm.get("evidence_recall")
        is_pano = bool(x["question"].get("is_panoramic", False))
        hit = (rec is not None and rec >= 0.5) if is_pano else bool(rm.get("hit_any"))
        if hit:
            evidence_hit_items.append(x)
        else:
            evidence_missed_items.append(x)

    cond_pass_rate = (
        round(
            sum(1 for x in evidence_hit_items if x["attribution"] == "PASS") / len(evidence_hit_items),
            4,
        )
        if evidence_hit_items
        else None
    )
    cond_score_acc = (
        round(
            (
                sum(1 for x in evidence_hit_items if x["attribution"] == "PASS")
                + 0.5 * sum(1 for x in evidence_hit_items if x["attribution"] == "PARTIAL")
            )
            / len(evidence_hit_items),
            4,
        )
        if evidence_hit_items
        else None
    )
    missed_evidence_rate = (
        round(len(evidence_missed_items) / len(non_refusal), 4) if non_refusal else None
    )

    refusal_items = [x for x in items if x["question"].get("expect_refusal", False)]
    refusal_acc = (
        round(
            sum(1 for x in refusal_items if x["attribution"] == "PASS") / len(refusal_items),
            4,
        )
        if refusal_items
        else None
    )

    hallucinations = sum(1 for x in items if bool(x["judge"].get("hallucination", False)))
    period_mixups = sum(1 for x in items if bool(x["judge"].get("period_mixup", False)))

    latencies = [float(x["response"].get("latency_ms", 0)) for x in items]
    prompt_toks = sum(int((x["response"].get("usage") or {}).get("prompt_tokens", 0)) for x in items)
    comp_toks = sum(int((x["response"].get("usage") or {}).get("completion_tokens", 0)) for x in items)
    total_toks = sum(int((x["response"].get("usage") or {}).get("total_tokens", 0)) for x in items)
    price = get_model_price(model_name)
    cost_rmb = estimate_cost_rmb(model_name, prompt_toks, comp_toks)

    by_group: dict[str, Any] = {}
    for g in sorted({str(x["question"].get("group", "")) for x in items if x["question"].get("group")}):
        by_group[g] = _bucket_stats([x for x in items if x["question"].get("group") == g])

    by_split: dict[str, Any] = {}
    for s in ("dev", "test"):
        sub = [x for x in items if x["question"].get("split") == s]
        if sub:
            by_split[s] = _bucket_stats(sub)

    by_model: dict[str, Any] = {}
    all_models = sorted({m for x in items for m in x["question"].get("target_models", [])})
    for m in all_models:
        by_model[m] = _bucket_stats([x for x in items if m in x["question"].get("target_models", [])])

    attr_counts: dict[str, int] = {}
    for x in items:
        label = x["attribution"]
        attr_counts[label] = attr_counts.get(label, 0) + 1

    return {
        "total": n,
        "model": model_name,
        "overall": overall,
        "conditional_acc_given_evidence_hit": {
            "hit_count": len(evidence_hit_items),
            "missed_count": len(evidence_missed_items),
            "missed_evidence_rate": missed_evidence_rate,
            "pass_rate": cond_pass_rate,
            "score_acc": cond_score_acc,
        },
        "safety": {
            "hallucination_count": hallucinations,
            "hallucination_rate": round(hallucinations / n, 4),
            "period_mixup_count": period_mixups,
            "period_mixup_rate": round(period_mixups / n, 4),
            "refusal_count": len(refusal_items),
            "refusal_acc": refusal_acc,
        },
        "performance": {
            "avg_latency_ms": round(sum(latencies) / n, 1),
            "p90_latency_ms": round(_percentile(latencies, 0.9), 1),
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "total_tokens": total_toks,
            "avg_tokens": round(total_toks / n, 1),
            "estimated_cost_rmb": cost_rmb,
            "cost_per_question_rmb": round(cost_rmb / n, 6),
            "price_is_estimate": price.is_estimate,
        },
        "attribution_counts": attr_counts,
        "by_group": by_group,
        "by_split": by_split,
        "by_business_model": by_model,
    }
