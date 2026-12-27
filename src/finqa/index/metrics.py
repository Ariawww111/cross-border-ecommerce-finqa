"""Structured financial metrics extraction from Section 2 main tables and SQL tool routing."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
from typing import Sequence

from finqa.models import RetrievalMode
from finqa.rag.router import RoutingPlan


_METRICS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS financial_metrics (
    company TEXT NOT NULL,
    stock_code TEXT NOT NULL,
    business_model TEXT NOT NULL,
    report_type TEXT NOT NULL,
    report_year INTEGER NOT NULL,
    report_period TEXT NOT NULL,
    metric TEXT NOT NULL,
    value_yuan REAL,
    prior_value_yuan REAL,
    yoy_pct REAL,
    page INTEGER NOT NULL,
    chunk_id TEXT NOT NULL,
    row_idx INTEGER NOT NULL,
    PRIMARY KEY (company, report_type, report_year, metric)
);
CREATE INDEX IF NOT EXISTS idx_metrics_lookup ON financial_metrics(company, report_type, metric);
"""

# Canonical metric keys -> (display_label, is_percent_metric)
METRIC_SPECS: dict[str, tuple[str, bool]] = {
    "revenue": ("营业收入", False),
    "net_profit": ("归属于上市公司股东的净利润", False),
    "deducted_net_profit": ("扣非归母净利润", False),
    "operating_cashflow": ("经营活动现金流净额", False),
    "roe": ("加权平均净资产收益率", True),
    "total_assets": ("总资产", False),
    "net_assets": ("归属于上市公司股东的净资产", False),
}

_METRIC_TRIGGERS: tuple[str, ...] = (
    "营收",
    "营业收入",
    "收入规模",
    "净利润",
    "归母",
    "增速",
    "增长率",
    "净资产收益率",
    "roe",
    "现金流",
)

_COMPARE_RANK_TRIGGERS: tuple[str, ...] = (
    "排名",
    "最高",
    "最低",
    "最快",
    "最慢",
    "谁",
    "前三",
    "后三",
    "对比",
    "比较",
    "分化",
)


@dataclass(frozen=True)
class MetricRow:
    """Single parsed metric row from a report's main financial table."""

    metric: str
    value: float | None
    prior_value: float | None
    yoy_pct: float | None


@dataclass(frozen=True)
class StoredMetricRecord:
    """Persisted financial metric row with source provenance."""

    company: str
    stock_code: str
    business_model: str
    report_type: str
    report_year: int
    report_period: str
    metric: str
    value_yuan: float | None
    prior_value_yuan: float | None
    yoy_pct: float | None
    page: int
    chunk_id: str
    row_idx: int


def _parse_number(cell: str) -> float | None:
    cleaned = cell.strip().replace(",", "").replace("，", "").replace(" ", "")
    if not cleaned or cleaned in ("-", "--", "—", "/", "不适用", "N/A"):
        return None
    cleaned = cleaned.rstrip("%")
    m = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def _split_md_row(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped.startswith("|"):
        return []
    inner = stripped.strip("|")
    return [c.strip() for c in inner.split("|")]


def _is_separator_row(cells: Sequence[str]) -> bool:
    return bool(cells) and all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in cells if c)


def _match_canonical_metric(label: str) -> str | None:
    norm = re.sub(r"\s+", "", label)
    if not norm:
        return None
    if norm.startswith("营业收入"):
        return "revenue"
    if "扣除非经常性损益" in norm and "净利润" in norm:
        return "deducted_net_profit"
    if "归属于上市公司股东" in norm and "净利润" in norm:
        return "net_profit"
    if "经营活动产生的现金流量净额" in norm:
        return "operating_cashflow"
    if "加权平均净资产收益率" in norm:
        return "roe"
    if norm.startswith("总资产") or norm.startswith("资产总额"):
        return "total_assets"
    if "归属于上市公司股东" in norm and "净资产" in norm:
        return "net_assets"
    return None


def parse_main_table(markdown: str) -> dict[str, MetricRow]:
    """Parse Section 2 '主要会计数据和财务指标' markdown table into canonical MetricRows.

    Handles wrapped multi-line Chinese metric labels and restatement columns (调整前/调整后).
    """
    raw_rows: list[list[str]] = []
    for line in markdown.splitlines():
        cells = _split_md_row(line)
        if not cells or _is_separator_row(cells):
            continue
        raw_rows.append(cells)

    if len(raw_rows) < 2:
        return {}

    # Detect header column indices.
    header = raw_rows[0]
    yoy_col = -1
    for idx, h in enumerate(header):
        if "增减" in h:
            yoy_col = idx
            break

    # Merge wrapped continuation rows where col 0 has text and all numeric columns are empty.
    merged_rows: list[list[str]] = []
    for row in raw_rows[1:]:
        label = row[0] if row else ""
        rest = row[1:] if len(row) > 1 else []
        if label and all(not c for c in rest) and merged_rows:
            merged_rows[-1][0] = f"{merged_rows[-1][0]}{label}"
            continue
        merged_rows.append(list(row))

    results: dict[str, MetricRow] = {}
    cur_yoy_col = yoy_col

    for row in merged_rows:
        if len(row) < 2:
            continue
        # Sub-header row inside the same table (e.g. | | 2025年末 | 2024年末 | 本年末比上年末增减 |)
        if not row[0] and any("增减" in c for c in row):
            for idx, h in enumerate(row):
                if "增减" in h:
                    cur_yoy_col = idx
                    break
            continue

        # Skip secondary header rows like "| 项目 | | 调整前 | 调整后 | 调整后 |"
        if row[0] in ("项目", "") or any("调整前" in c or "调整后" in c for c in row):
            continue

        metric_key = _match_canonical_metric(row[0])
        if not metric_key or metric_key in results:
            continue

        current_val = _parse_number(row[1]) if len(row) > 1 else None
        if cur_yoy_col > 0 and cur_yoy_col < len(row):
            yoy_val = _parse_number(row[cur_yoy_col])
            prior_col = cur_yoy_col - 1
            prior_val = _parse_number(row[prior_col]) if prior_col >= 2 else None
        else:
            prior_val = _parse_number(row[2]) if len(row) > 2 else None
            yoy_val = _parse_number(row[3]) if len(row) > 3 else None

        if current_val is None and yoy_val is None:
            continue

        results[metric_key] = MetricRow(
            metric=metric_key,
            value=current_val,
            prior_value=prior_val,
            yoy_pct=yoy_val,
        )

    return results


def build_metrics_table(db_path: Path | str) -> int:
    """Extract Section 2 main financial metrics for all reports in chunks.db into financial_metrics."""
    target = Path(db_path)
    if not target.is_file():
        raise FileNotFoundError(f"chunks.db not found at {target}")

    sql = """
    SELECT row_idx, chunk_id, company, stock_code, business_model, report_type,
           report_year, report_period, section, subsection, page_start, content
    FROM chunks
    WHERE chunk_type = 'table'
      AND content LIKE '%营业收入%'
      AND content LIKE '%归属于上市公司股东%'
      AND (content LIKE '%本年比上年增减%' OR content LIKE '%本报告期比上年同期增减%')
    ORDER BY company ASC, report_type ASC,
             CASE WHEN section LIKE '%主要财务指标%' OR subsection LIKE '%主要会计数据和财务指标%' THEN 0 ELSE 1 END ASC,
             page_start ASC, row_idx ASC
    """

    with closing(sqlite3.connect(target)) as conn:
        candidates = conn.execute(sql).fetchall()

        chosen: dict[tuple[str, str, int], tuple] = {}
        for row in candidates:
            key = (str(row[2]), str(row[5]), int(row[6]))
            if key not in chosen:
                chosen[key] = row

        insert_rows: list[tuple] = []
        for row in chosen.values():
            (
                row_idx,
                chunk_id,
                company,
                stock_code,
                business_model,
                report_type,
                report_year,
                report_period,
                _section,
                _subsection,
                page_start,
                content,
            ) = row
            parsed = parse_main_table(str(content))
            for metric_key, mrow in parsed.items():
                insert_rows.append(
                    (
                        company,
                        stock_code,
                        business_model,
                        report_type,
                        int(report_year),
                        report_period,
                        metric_key,
                        mrow.value,
                        mrow.prior_value,
                        mrow.yoy_pct,
                        int(page_start),
                        chunk_id,
                        int(row_idx),
                    )
                )

        with conn:
            conn.execute("DROP TABLE IF EXISTS financial_metrics")
            conn.executescript(_METRICS_SCHEMA_SQL)
            conn.executemany(
                """
                INSERT OR REPLACE INTO financial_metrics VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                insert_rows,
            )

    return len(insert_rows)


class MetricsStore:
    """Read-only query interface over the structured financial_metrics SQLite table."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    def exists(self) -> bool:
        if not self.db_path.is_file():
            return False
        with closing(sqlite3.connect(self.db_path)) as conn:
            row = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='financial_metrics'"
            ).fetchone()
        return row is not None

    def query(
        self,
        *,
        companies: Sequence[str] | None = None,
        report_type: str | None = None,
        metrics: Sequence[str] | None = None,
    ) -> list[StoredMetricRecord]:
        if not self.exists():
            return []
        clauses: list[str] = []
        params: list[str] = []
        if companies:
            placeholders = ",".join("?" for _ in companies)
            clauses.append(f"company IN ({placeholders})")
            params.extend(companies)
        if report_type and report_type != "all":
            clauses.append("report_type = ?")
            params.append(report_type)
        if metrics:
            placeholders = ",".join("?" for _ in metrics)
            clauses.append(f"metric IN ({placeholders})")
            params.extend(metrics)

        sql = (
            "SELECT company, stock_code, business_model, report_type, report_year, "
            "report_period, metric, value_yuan, prior_value_yuan, yoy_pct, page, chunk_id, row_idx "
            "FROM financial_metrics"
        )
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY report_type ASC, company ASC, metric ASC"

        with closing(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute(sql, params).fetchall()

        return [
            StoredMetricRecord(
                company=str(r[0]),
                stock_code=str(r[1]),
                business_model=str(r[2]),
                report_type=str(r[3]),
                report_year=int(r[4]),
                report_period=str(r[5]),
                metric=str(r[6]),
                value_yuan=float(r[7]) if r[7] is not None else None,
                prior_value_yuan=float(r[8]) if r[8] is not None else None,
                yoy_pct=float(r[9]) if r[9] is not None else None,
                page=int(r[10]),
                chunk_id=str(r[11]),
                row_idx=int(r[12]),
            )
            for r in rows
        ]


def needs_metrics_tool(question: str, plan: RoutingPlan) -> bool:
    """Return True when the question asks for structured main-table financial metrics comparison/ranking."""
    lowered = question.lower()
    has_metric = any(kw in lowered for kw in _METRIC_TRIGGERS)
    if not has_metric:
        return False
    has_compare_or_rank = any(kw in question for kw in _COMPARE_RANK_TRIGGERS)
    return has_compare_or_rank or plan.mode != RetrievalMode.SINGLE_COMPANY


def select_requested_metrics(question: str) -> tuple[list[str], str, bool]:
    """Identify which metrics to query and how to sort the deterministic table.

    Returns (metric_keys, primary_sort_metric, sort_by_yoy).
    """
    lowered = question.lower()
    selected: list[str] = []
    if any(k in lowered for k in ("营收", "营业收入", "收入规模", "收入")):
        selected.append("revenue")
    if any(k in lowered for k in ("净利润", "归母", "亏损", "盈利")):
        selected.append("net_profit")
    if "扣非" in question:
        selected.append("deducted_net_profit")
    if "现金流" in question:
        selected.append("operating_cashflow")
    if "roe" in lowered or "净资产收益率" in question:
        selected.append("roe")
    if not selected:
        selected = ["revenue", "net_profit"]

    sort_by_yoy = any(k in question for k in ("增速", "增长率", "最快", "最慢", "同比"))
    primary = selected[0]
    if "净利润" in question and not any(k in question for k in ("营收", "营业收入")):
        primary = "net_profit"
    return selected, primary, sort_by_yoy


def format_metrics_tool_block(
    records: Sequence[StoredMetricRecord],
    chunk_id_to_index: dict[str, int],
    *,
    primary_metric: str,
    sort_by_yoy: bool,
) -> str:
    """Render a deterministic, pre-sorted Markdown table for the LLM prompt."""
    if not records:
        return ""

    # Group records by (report_period, metric)
    by_group: dict[tuple[str, str], list[StoredMetricRecord]] = {}
    for rec in records:
        by_group.setdefault((rec.report_period, rec.metric), []).append(rec)

    sections: list[str] = [
        "【结构化指标工具结果（SQLite 主表精确查询；排序由程序确定性计算，请直接引用并标注对应出处编号）】"
    ]

    # Put primary metric first
    ordered_keys = sorted(
        by_group.keys(),
        key=lambda k: (0 if k[1] == primary_metric else 1, k[0], k[1]),
    )

    for report_period, metric_key in ordered_keys:
        group_rows = list(by_group[(report_period, metric_key)])
        label, is_pct = METRIC_SPECS.get(metric_key, (metric_key, False))

        def _sort_key(r: StoredMetricRecord) -> tuple[int, float]:
            val = r.yoy_pct if sort_by_yoy else r.value_yuan
            if val is None:
                return (1, 0.0)
            return (0, -val)

        group_rows.sort(key=_sort_key)
        sort_desc = "按同比增减降序" if sort_by_yoy else "按数值降序"
        val_col = "数值(%)" if is_pct else "数值(亿元)"

        sections.append(f"\n#### {report_period} — {label}（{sort_desc}）")
        sections.append(f"| 排名 | 公司 | 模式标签 | 报告期 | {val_col} | 同比 | 出处 |")
        sections.append("| :---: | :--- | :---: | :---: | ---: | ---: | :---: |")

        for rank, rec in enumerate(group_rows, start=1):
            if rec.value_yuan is None:
                val_str = "未披露"
            elif is_pct:
                val_str = f"{rec.value_yuan:.2f}%"
            else:
                val_str = f"{rec.value_yuan / 1e8:.2f}"
            yoy_str = f"{rec.yoy_pct:+.2f}%" if rec.yoy_pct is not None else "未披露"
            cit_idx = chunk_id_to_index.get(rec.chunk_id)
            cit_str = f"[{cit_idx}]" if cit_idx is not None else f"p.{rec.page}"
            sections.append(
                f"| {rank} | {rec.company} | {rec.business_model} | {rec.report_period} | "
                f"{val_str} | {yoy_str} | {cit_str} |"
            )

    return "\n".join(sections)
