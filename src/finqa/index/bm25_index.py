"""Chinese financial-domain BM25 index using jieba + BM25Okapi."""

from __future__ import annotations

import logging
from pathlib import Path
import pickle
import re
from typing import Sequence

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from finqa.config import COMPANIES
from finqa.models import BusinessModel, DocumentChunk


jieba.setLogLevel(logging.WARNING)

_FINANCE_DOMAIN_TERMS: tuple[str, ...] = (
    "营业收入",
    "营业总收入",
    "营业成本",
    "归母净利润",
    "归属于上市公司股东的净利润",
    "扣非净利润",
    "扣除非经常性损益",
    "经营活动产生的现金流量净额",
    "经营现金流",
    "基本每股收益",
    "稀释每股收益",
    "加权平均净资产收益率",
    "毛利率",
    "净利率",
    "研发费用",
    "研发投入",
    "研发费用率",
    "销售费用",
    "销售费用率",
    "管理费用",
    "财务费用",
    "资产负债率",
    "存货周转率",
    "存货跌价准备",
    "应收账款",
    "合同负债",
    "跨境电商",
    "品牌出海",
    "自有品牌",
    "平台型卖家",
    "服务型",
    "复合型",
    "B2B平台",
    "公共海外仓",
    "海外仓",
    "跨境物流",
    "境外收入",
    "海外营收",
    "第三方平台",
    "独立站",
    "亚马逊",
    "中国制造网",
    "社交电商",
    "泛品",
    "精品",
    "亿迈",
    "年度报告",
    "半年度报告",
    "年报",
    "半年报",
    "中报",
    "关税",
    "汇率波动",
    "海运费",
    "充电储能",
    "智能创新",
    "智能影音",
    "人体工学",
)

_DICT_INITIALIZED = False
_VALID_TOKEN_RE = re.compile(r"[\u4e00-\u9fffa-z0-9]")


def _ensure_jieba_dict() -> None:
    global _DICT_INITIALIZED
    if _DICT_INITIALIZED:
        return
    for term in _FINANCE_DOMAIN_TERMS:
        jieba.add_word(term)
    for company in COMPANIES:
        jieba.add_word(company.name)
        jieba.add_word(company.stock_code)
        for alias in company.aliases:
            jieba.add_word(alias)
    for bm in BusinessModel:
        jieba.add_word(bm.value)
    _DICT_INITIALIZED = True


def tokenize_zh(text: str) -> list[str]:
    """Tokenize Chinese/English financial text for BM25 indexing & querying."""
    _ensure_jieba_dict()
    raw_tokens = jieba.lcut_for_search(text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        cleaned = tok.strip()
        if not cleaned or not _VALID_TOKEN_RE.search(cleaned):
            continue
        tokens.append(cleaned)
    return tokens


class BM25Index:
    """Persistent BM25Okapi index aligned 1-to-1 with IndexStore row indices."""

    def __init__(self, tokenized_corpus: list[list[str]] | None = None) -> None:
        self._corpus: list[list[str]] = tokenized_corpus or []
        self._bm25: BM25Okapi | None = BM25Okapi(self._corpus) if self._corpus else None

    @classmethod
    def from_chunks(cls, chunks: Sequence[DocumentChunk]) -> "BM25Index":
        tokenized = [tokenize_zh(c.embedding_text()) for c in chunks]
        return cls(tokenized)

    def save(self, path: Path | str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as f:
            pickle.dump({"corpus": self._corpus}, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path | str) -> "BM25Index":
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        return cls(payload["corpus"])

    @property
    def size(self) -> int:
        return len(self._corpus)

    def search(
        self,
        query: str,
        *,
        candidate_indices: np.ndarray | None = None,
        top_k: int = 30,
    ) -> list[tuple[int, float]]:
        """Return [(row_idx, bm25_score)] sorted descending for non-zero matches."""
        if self._bm25 is None or not self._corpus:
            return []
        q_tokens = tokenize_zh(query)
        if not q_tokens:
            return []

        scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)

        if candidate_indices is not None:
            if len(candidate_indices) == 0:
                return []
            sub_scores = scores[candidate_indices]
            pos_mask = sub_scores > 0
            if not np.any(pos_mask):
                return []
            pos_local = np.flatnonzero(pos_mask)
            order = pos_local[np.argsort(sub_scores[pos_local])[::-1][:top_k]]
            return [(int(candidate_indices[i]), float(sub_scores[i])) for i in order]

        pos_idx = np.flatnonzero(scores > 0)
        if len(pos_idx) == 0:
            return []
        order = pos_idx[np.argsort(scores[pos_idx])[::-1][:top_k]]
        return [(int(i), float(scores[i])) for i in order]
