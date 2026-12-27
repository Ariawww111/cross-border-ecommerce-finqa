"""Deterministic financial-domain query expansion for BM25 retrieval."""

from __future__ import annotations

# Rule-based financial synonym dictionary derived from dev-set (Q01-Q10) failure analysis
# and standard A-share annual/semi-annual report section terminology.
# Expanded terms are appended ONLY to BM25 queries; vector search always uses the raw question.
_SYNONYM_RULES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (
        ("平台", "渠道"),
        ("分渠道", "销售渠道", "Amazon", "亚马逊", "eBay", "Walmart", "沃尔玛", "TEMU", "速卖通", "独立站", "第三方平台", "线上", "线下"),
    ),
    (
        ("营收增速", "收入增长", "增速", "增长率"),
        ("主要会计数据和财务指标", "营业收入", "本年比上年增减", "本报告期比上年同期增减"),
    ),
    (
        ("营收", "营业收入", "收入规模"),
        ("营业收入", "主要会计数据和财务指标"),
    ),
    (
        ("净利润", "归母"),
        ("归属于上市公司股东的净利润", "主要会计数据和财务指标"),
    ),
    (
        ("风险",),
        ("公司面临的风险和应对措施", "经营风险", "未来发展的展望"),
    ),
    (
        ("毛利率",),
        ("营业收入构成", "毛利率", "营业成本"),
    ),
    (
        ("品类", "产品线", "收入结构", "分地区", "业务结构"),
        ("营业收入构成", "分产品", "分地区", "分行业"),
    ),
    (
        ("客户集中度", "前五大客户"),
        ("前五名客户", "销售额合计", "占年度销售总额比例"),
    ),
    (
        ("研发",),
        ("研发投入", "研发人员", "研发费用"),
    ),
    (
        ("体系", "竞争优势", "核心竞争力"),
        ("核心竞争力分析", "竞争优势"),
    ),
    (
        ("海外仓", "物流"),
        ("海外仓", "仓储", "跨境物流"),
    ),
    (
        ("AI", "ai", "人工智能"),
        ("AI", "人工智能", "大模型", "AIGC", "数字化"),
    ),
)


def expand_query(question: str) -> tuple[str, list[str]]:
    """Expand a user question with standard A-share financial report terms for BM25.

    Returns (expanded_query, added_terms).
    """
    lowered = question.lower()
    added: list[str] = []
    seen: set[str] = set()

    for triggers, expansions in _SYNONYM_RULES:
        if any(t.lower() in lowered for t in triggers):
            for term in expansions:
                key = term.lower()
                if key not in seen and key not in lowered:
                    seen.add(key)
                    added.append(term)

    if not added:
        return question, []
    return f"{question} {' '.join(added)}", added
