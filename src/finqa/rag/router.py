"""Three-dimensional query router: company, business model tag, and report type."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal

from finqa.config import (
    BUSINESS_MODEL_KEYWORDS,
    COMPANIES,
    COMPANY_NAMES,
    get_companies_by_model,
    get_company,
)
from finqa.models import BusinessModel, QARequest, RetrievalMode


_PANORAMIC_KEYWORDS: tuple[str, ...] = (
    "这10家",
    "这十家",
    "10家",
    "十家",
    "全部公司",
    "所有公司",
    "全行业",
    "行业",
    "全景",
    "横向",
    "排名",
    "排行",
    "最高",
    "最低",
    "前几",
    "各家",
    "各公司",
    "哪些公司",
    "哪几家",
    "谁的",
    "整体对比",
    "全部",
)

_SEMI_ANNUAL_PATTERNS: tuple[str, ...] = (
    r"半年报",
    r"半年度报告",
    r"半年度",
    r"中报",
    r"上半年",
    r"(?<![a-z0-9])h1(?![a-z0-9])",
    r"2026年?上半",
    r"2026半年",
    r"2026中报",
    r"最新进展",
    r"最新半年",
)

_ANNUAL_PATTERNS: tuple[str, ...] = (
    r"(?<!半)年报",
    r"(?<!半)年度报告",
    r"全年",
    r"2025年?度",
    r"2025年报",
    r"2025全年",
)

_SEMI_ANNUAL_RE = re.compile("|".join(_SEMI_ANNUAL_PATTERNS), re.IGNORECASE)
_ANNUAL_RE = re.compile("|".join(_ANNUAL_PATTERNS), re.IGNORECASE)

_SEMI_ANNUAL_V2_RE = re.compile(
    "|".join((*_SEMI_ANNUAL_PATTERNS, r"2026年上半")),
    re.IGNORECASE,
)
_ANNUAL_V2_RE = re.compile(
    "|".join((*_ANNUAL_PATTERNS, r"2025年(?!上半|半年|中报|第?[一二三四1-4]季)")),
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RoutingPlan:
    """Resolved retrieval filters, routing mode, and per-company quota."""

    mode: RetrievalMode
    target_companies: list[str]
    detected_companies: list[str]
    detected_models: list[BusinessModel]
    resolved_report_type: Literal["all", "annual", "semi_annual"]
    top_k: int
    per_company_k: int


def detect_companies_in_text(question: str) -> list[str]:
    """Detect canonical company names mentioned in a user question."""
    lowered = question.lower()
    matched: list[str] = []
    seen: set[str] = set()

    for company in COMPANIES:
        candidates = [company.name, company.stock_code, *company.aliases]
        for token in candidates:
            if not token:
                continue
            if token.isascii():
                if re.search(rf"(?<![a-z0-9]){re.escape(token.lower())}(?![a-z0-9])", lowered):
                    if company.name not in seen:
                        seen.add(company.name)
                        matched.append(company.name)
                    break
            else:
                if token in question:
                    if company.name not in seen:
                        seen.add(company.name)
                        matched.append(company.name)
                    break
    return matched


def detect_business_models_in_text(question: str) -> list[BusinessModel]:
    """Detect business model tags mentioned in a user question."""
    lowered = question.lower()
    matched: list[BusinessModel] = []
    for model, keywords in BUSINESS_MODEL_KEYWORDS.items():
        for kw in keywords:
            if kw.isascii():
                if re.search(rf"(?<![a-z0-9]){re.escape(kw.lower())}(?![a-z0-9])", lowered):
                    matched.append(model)
                    break
            elif kw in question:
                matched.append(model)
                break
    return matched


def detect_report_type_in_text(
    question: str,
    *,
    v2: bool = True,
) -> Literal["all", "annual", "semi_annual"]:
    """Detect whether a question asks specifically about annual, semi-annual, or both."""
    if v2:
        compact = re.sub(r"\s+", "", question)
        has_semi = bool(_SEMI_ANNUAL_V2_RE.search(compact))
        has_annual = bool(_ANNUAL_V2_RE.search(compact))
    else:
        has_semi = bool(_SEMI_ANNUAL_RE.search(question))
        has_annual = bool(_ANNUAL_RE.search(question))
    if has_semi and not has_annual:
        return "semi_annual"
    if has_annual and not has_semi:
        return "annual"
    return "all"


def _has_panoramic_signal(question: str) -> bool:
    return any(kw in question for kw in _PANORAMIC_KEYWORDS)


def route_query(request: QARequest, *, regex_v2: bool = True) -> RoutingPlan:
    """Resolve companies, business model tags, report_type, and retrieval quota."""
    detected_companies = detect_companies_in_text(request.question)
    detected_models = detect_business_models_in_text(request.question)

    # Dimension B: Report type
    if request.report_type in ("annual", "semi_annual", "all"):
        resolved_report_type: Literal["all", "annual", "semi_annual"] = request.report_type
    else:
        resolved_report_type = detect_report_type_in_text(request.question, v2=regex_v2)

    # Dimension A: Target companies (explicit UI filters take priority over auto-detection)
    explicit_companies: list[str] = []
    if request.companies:
        for item in request.companies:
            info = get_company(item)
            name = info.name if info else item.strip()
            if name and name not in explicit_companies:
                explicit_companies.append(name)

    if request.business_models:
        for model in request.business_models:
            for info in get_companies_by_model(model):
                if info.name not in explicit_companies:
                    explicit_companies.append(info.name)

    if explicit_companies:
        target_companies = explicit_companies
    else:
        combined: list[str] = list(detected_companies)
        for model in detected_models:
            for info in get_companies_by_model(model):
                if info.name not in combined:
                    combined.append(info.name)

        if combined and not (_has_panoramic_signal(request.question) and len(combined) == 1 and not detected_models):
            target_companies = combined
        elif _has_panoramic_signal(request.question) or not combined:
            target_companies = list(COMPANY_NAMES)
        else:
            target_companies = combined

    # Dimension C: Retrieval mode and balanced per-company quota
    if len(target_companies) == 1:
        mode = RetrievalMode.SINGLE_COMPANY
        per_company_k = request.top_k
    elif len(target_companies) >= len(COMPANY_NAMES):
        mode = RetrievalMode.PANORAMIC
        per_company_k = max(1, request.per_company_k)
    else:
        mode = RetrievalMode.MULTI_COMPANY
        # For 2-4 companies, give at least 3 chunks per company when user left default per_company_k=2.
        per_company_k = max(request.per_company_k, 3) if len(target_companies) <= 4 else request.per_company_k

    return RoutingPlan(
        mode=mode,
        target_companies=target_companies,
        detected_companies=detected_companies,
        detected_models=detected_models,
        resolved_report_type=resolved_report_type,
        top_k=request.top_k,
        per_company_k=per_company_k,
    )
