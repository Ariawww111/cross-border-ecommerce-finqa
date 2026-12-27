"""Unit and integration tests for M4: async embedder, SQLite+NumPy store, BM25, router, retriever, QA."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Sequence

import httpx
import numpy as np

from finqa.index.bm25_index import BM25Index, tokenize_zh
from finqa.index.builder import build_hybrid_index
from finqa.index.embedder import (
    DashScopeAsyncEmbedder,
    l2_normalize,
    parse_dashscope_async_result_bytes,
    sanitize_single_line_text,
)
from finqa.index.store import IndexStore
from finqa.models import (
    BusinessModel,
    ChunkType,
    DocumentChunk,
    QARequest,
    ReportType,
    RetrievalMode,
    TokenUsage,
)
from finqa.rag.prompts import build_qa_messages, extract_cited_indices
from finqa.rag.qa_engine import QAEngine
from finqa.rag.retriever import HybridRetriever, fuse_rrf
from finqa.rag.router import route_query


class _DeterministicEmbedder:
    """Fast deterministic 8-dim fake embedder for offline unit & integration tests."""

    document_model = "fake-embed-doc"
    query_model = "fake-embed-query"

    def __init__(self) -> None:
        self.doc_calls = 0

    @staticmethod
    def _vec(text: str) -> np.ndarray:
        v = np.zeros(8, dtype=np.float32)
        keywords = [
            "营业收入",
            "净利润",
            "毛利率",
            "海外仓",
            "亚马逊",
            "中国制造网",
            "安克创新",
            "乐歌股份",
        ]
        for idx, kw in enumerate(keywords):
            if kw in text:
                v[idx] += 2.0
        v[len(text) % 8] += 0.1
        return l2_normalize(v)

    def embed_documents(self, texts: Sequence[str], *, on_progress=None) -> tuple[np.ndarray, int]:
        self.doc_calls += 1
        mat = np.vstack([self._vec(t) for t in texts]).astype(np.float32)
        return mat, len(texts) * 50

    def embed_query(self, text: str) -> tuple[np.ndarray, int]:
        return self._vec(text), 20


class _FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.last_messages: list[dict[str, str]] = []

    def generate(self, messages: list[dict[str, str]]) -> tuple[str, TokenUsage]:
        self.last_messages = messages
        return self.reply, TokenUsage(prompt_tokens=1200, completion_tokens=180, total_tokens=1380)


class _FakeReranker:
    def rerank(self, query: str, documents: Sequence[str], *, top_n: int) -> list[tuple[int, float]]:
        # Reverse order deterministically to verify rerank reordering is applied.
        indices = list(range(len(documents)))[::-1][:top_n]
        return [(idx, 0.99 - pos * 0.1) for pos, idx in enumerate(indices)]


def _make_sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="300866_2025_annual_p007_c0001",
            company="安克创新",
            stock_code="300866",
            business_model=BusinessModel.OWN_BRAND,
            report_type=ReportType.ANNUAL,
            report_year=2025,
            report_title="安克创新2025年年度报告",
            section="第二节 公司简介和主要财务指标",
            page_start=7,
            page_end=7,
            chunk_type=ChunkType.TABLE,
            content="| 项目 | 2025年 |\n| --- | --- |\n| 营业收入 | 305.14亿元 |\n| 归母净利润 | 25.45亿元 |",
        ),
        DocumentChunk(
            chunk_id="300866_2026_semi_annual_p006_c0002",
            company="安克创新",
            stock_code="300866",
            business_model=BusinessModel.OWN_BRAND,
            report_type=ReportType.SEMI_ANNUAL,
            report_year=2026,
            report_title="安克创新2026年半年度报告",
            section="第二节 公司简介和主要财务指标",
            page_start=6,
            page_end=6,
            chunk_type=ChunkType.TABLE,
            content="| 项目 | 2026上半年 |\n| --- | --- |\n| 营业收入 | 160.00亿元 |\n| 亚马逊占比 | 51.0% |",
        ),
        DocumentChunk(
            chunk_id="300729_2025_annual_p015_c0003",
            company="乐歌股份",
            stock_code="300729",
            business_model=BusinessModel.SERVICE_HYBRID,
            report_type=ReportType.ANNUAL,
            report_year=2025,
            report_title="乐歌股份2025年年度报告",
            section="第三节 管理层讨论与分析",
            page_start=15,
            page_end=15,
            chunk_type=ChunkType.TEXT,
            content="乐歌股份公共海外仓业务高速增长，毛利率持续改善。",
        ),
        DocumentChunk(
            chunk_id="002315_2025_annual_p010_c0004",
            company="焦点科技",
            stock_code="002315",
            business_model=BusinessModel.B2B_PLATFORM,
            report_type=ReportType.ANNUAL,
            report_year=2025,
            report_title="焦点科技2025年年度报告",
            section="第三节 管理层讨论与分析",
            page_start=10,
            page_end=10,
            chunk_type=ChunkType.TEXT,
            content="中国制造网B2B平台毛利率高达80%，AI麦可服务持续放量。",
        ),
    ]


def test_dashscope_async_embedder_mock_lifecycle() -> None:
    assert sanitize_single_line_text("第一行\n\t第二行  ") == "第一行 第二行"

    # Build gzipped out-of-order JSONL response to verify text_index realignment.
    jsonl_lines = [
        json.dumps({"text_index": 1, "embedding": [0.0, 3.0, 4.0], "usage": {"total_tokens": 12}}),
        json.dumps({"text_index": 0, "embedding": [3.0, 4.0, 0.0], "usage": {"total_tokens": 10}}),
    ]
    gz_bytes = gzip.compress("\n".join(jsonl_lines).encode("utf-8"))

    poll_count = 0
    captured_submit_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        url = str(request.url)
        if "/api/v1/uploads" in url:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "upload_host": "https://dashscope-file-mgr.oss-cn-beijing.aliyuncs.com",
                        "upload_dir": "temp/dir123",
                        "oss_access_key_id": "ak_test",
                        "signature": "sig_test",
                        "policy": "pol_test",
                        "x_oss_object_acl": "private",
                        "x_oss_forbid_overwrite": "true",
                    }
                },
            )
        if "oss-cn-beijing.aliyuncs.com" in url:
            return httpx.Response(200)
        if "/services/embeddings/text-embedding/text-embedding" in url:
            body = json.loads(request.content.decode("utf-8"))
            if request.headers.get("X-DashScope-Async") == "enable":
                captured_submit_headers.update(dict(request.headers))
                assert body["model"] == "text-embedding-async-v2"
                assert body["input"]["url"].startswith("oss://temp/dir123/")
                return httpx.Response(200, json={"output": {"task_id": "task_abc_123"}})
            # Sync query embedding via text-embedding-v2
            assert body["model"] == "text-embedding-v2"
            assert body["parameters"]["text_type"] == "query"
            return httpx.Response(
                200,
                json={
                    "output": {"embeddings": [{"text_index": 0, "embedding": [0.6, 0.8, 0.0]}]},
                    "usage": {"total_tokens": 8},
                },
            )
        if "/api/v1/tasks/task_abc_123" in url:
            poll_count += 1
            if poll_count == 1:
                return httpx.Response(200, json={"output": {"task_status": "RUNNING"}})
            return httpx.Response(
                200,
                json={
                    "output": {
                        "task_status": "SUCCEEDED",
                        "url": "https://results.example.com/emb.jsonl.gz",
                    },
                    "usage": {"total_tokens": 22},
                },
            )
        if url == "https://results.example.com/emb.jsonl.gz":
            return httpx.Response(200, content=gz_bytes)
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = DashScopeAsyncEmbedder(
        api_key="sk-test-key",
        model="text-embedding-async-v2",
        query_model="text-embedding-v2",
        poll_interval_s=0.0,
        http_client=client,
    )

    vecs, tokens = embedder.embed_documents(["文本0", "文本1"])
    assert vecs.shape == (2, 3)
    assert tokens == 22
    assert captured_submit_headers.get("x-dashscope-async") == "enable"
    assert captured_submit_headers.get("x-dashscope-ossresourceresolve") == "enable"
    assert np.allclose(vecs[0], [0.6, 0.8, 0.0], atol=1e-5)
    assert np.allclose(vecs[1], [0.0, 0.6, 0.8], atol=1e-5)

    q_vec, q_tokens = embedder.embed_query("安克创新营收")
    assert q_vec.shape == (3,)
    assert q_tokens == 8
    assert np.allclose(q_vec, [0.6, 0.8, 0.0], atol=1e-5)


def test_dashscope_async_partial_500_auto_recovers_via_sync() -> None:
    # Simulate 2 lines: index 0 succeeds via async, index 1 gets transient 500 InternalError
    jsonl_lines = [
        json.dumps({"output": {"text_index": 0, "code": 200, "message": "Success", "embedding": [3.0, 4.0, 0.0], "usage": {"total_tokens": 10}}}),
        json.dumps({"output": {"text_index": 1, "code": 500, "message": "InternalError", "embedding": []}}),
    ]
    gz_bytes = gzip.compress("\n".join(jsonl_lines).encode("utf-8"))
    sync_fallback_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal sync_fallback_calls
        url = str(request.url)
        if "/api/v1/uploads" in url:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "upload_host": "https://dashscope-file-mgr.oss-cn-beijing.aliyuncs.com",
                        "upload_dir": "temp/dir999",
                        "oss_access_key_id": "ak",
                        "signature": "sig",
                        "policy": "pol",
                    }
                },
            )
        if "oss-cn-beijing.aliyuncs.com" in url:
            return httpx.Response(200)
        if "/services/embeddings/text-embedding/text-embedding" in url:
            body = json.loads(request.content.decode("utf-8"))
            if request.headers.get("X-DashScope-Async") == "enable":
                return httpx.Response(200, json={"output": {"task_id": "task_partial_1"}})
            sync_fallback_calls += 1
            assert body["model"] == "text-embedding-v2"
            assert body["parameters"]["text_type"] == "document"
            return httpx.Response(
                200,
                json={
                    "output": {"embeddings": [{"text_index": 0, "embedding": [0.0, 3.0, 4.0]}]},
                    "usage": {"total_tokens": 11},
                },
            )
        if "/api/v1/tasks/task_partial_1" in url:
            return httpx.Response(
                200,
                json={
                    "output": {"task_status": "SUCCEEDED", "url": "https://results.example.com/partial.gz"},
                    "usage": {"total_tokens": 10},
                },
            )
        if url == "https://results.example.com/partial.gz":
            return httpx.Response(200, content=gz_bytes)
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = DashScopeAsyncEmbedder(
        api_key="sk-test",
        poll_interval_s=0.0,
        http_client=client,
    )
    vecs, tokens = embedder.embed_documents(["ok text", "transient error text"])
    assert sync_fallback_calls == 1
    assert vecs.shape == (2, 3)
    assert tokens == 21
    assert np.allclose(vecs[0], [0.6, 0.8, 0.0], atol=1e-5)
    assert np.allclose(vecs[1], [0.0, 0.6, 0.8], atol=1e-5)


def test_parse_dashscope_async_format_b() -> None:
    # Real DashScope text-embedding-async-v2 output line format: {"output": {"text_index": ..., "embedding": ...}}
    real_lines = "\n".join(
        [
            json.dumps({"output": {"text_index": 1, "embedding": [0.0, 1.0], "code": "", "message": "", "usage": {"total_tokens": 9}}}),
            json.dumps({"output": {"text_index": 0, "embedding": [1.0, 0.0], "code": "", "message": "", "usage": {"total_tokens": 6}}}),
        ]
    ).encode("utf-8")
    mat_real, toks_real = parse_dashscope_async_result_bytes(gzip.compress(real_lines), expected_count=2)
    assert mat_real.shape == (2, 2)
    assert toks_real == 15
    assert np.allclose(mat_real[0], [1.0, 0.0])
    assert np.allclose(mat_real[1], [0.0, 1.0])

    payload = json.dumps(
        {
            "output": {
                "embeddings": [
                    {"text_index": 0, "embedding": [1.0, 0.0]},
                    {"text_index": 1, "embedding": [0.0, 1.0]},
                ]
            },
            "usage": {"total_tokens": 15},
        }
    ).encode("utf-8")
    mat, tokens = parse_dashscope_async_result_bytes(payload, expected_count=2)
    assert mat.shape == (2, 2)
    assert tokens == 15


def test_route_query_three_dimensions() -> None:
    # 1. Single company + annual report
    p1 = route_query(QARequest(question="安克创新2025年报的营业收入和净利润是多少？"))
    assert p1.mode == RetrievalMode.SINGLE_COMPANY
    assert p1.target_companies == ["安克创新"]
    assert p1.resolved_report_type == "annual"

    # 2. Single company via alias + semi-annual report
    p2 = route_query(QARequest(question="中国制造网2026半年报付费会员有什么最新进展？"))
    assert p2.mode == RetrievalMode.SINGLE_COMPANY
    assert p2.target_companies == ["焦点科技"]
    assert p2.resolved_report_type == "semi_annual"

    # 3. Business model tag comparison (自有品牌 vs 平台型卖家)
    p3 = route_query(QARequest(question="对比自有品牌和平台型卖家2026半年报的毛利率差异"))
    assert p3.mode == RetrievalMode.MULTI_COMPANY
    assert p3.resolved_report_type == "semi_annual"
    assert set(p3.detected_models) == {BusinessModel.OWN_BRAND, BusinessModel.PLATFORM_SELLER}
    assert len(p3.target_companies) == 7

    # 4. Panoramic 10-company query
    p4 = route_query(QARequest(question="这10家跨境电商公司2025年报谁的毛利率最高？"))
    assert p4.mode == RetrievalMode.PANORAMIC
    assert len(p4.target_companies) == 10
    assert p4.resolved_report_type == "annual"

    # 5. Explicit UI override beats auto-detection
    p5 = route_query(
        QARequest(
            question="安克创新毛利率怎么样",
            companies=["乐歌股份", "致欧科技"],
            report_type="semi_annual",
        )
    )
    assert p5.mode == RetrievalMode.MULTI_COMPANY
    assert p5.target_companies == ["乐歌股份", "致欧科技"]
    assert p5.resolved_report_type == "semi_annual"


def test_rrf_fusion_prefers_dual_channel_agreement() -> None:
    vec = [(10, 0.92), (20, 0.89), (30, 0.80)]
    bm25 = [(20, 9.5), (40, 8.1), (10, 5.2)]
    fused = fuse_rrf(vec, bm25, rrf_k=60)
    # Row 20 is rank 2 in vec + rank 1 in bm25; row 10 is rank 1 in vec + rank 3 in bm25 -> row 20 wins!
    assert fused[0][0] == 20
    assert fused[1][0] == 10
    assert fused[0][1].vec_score == 0.89
    assert fused[0][1].bm25_score == 9.5


def test_build_index_cache_hybrid_retrieval_and_qa_engine(tmp_path: Path) -> None:
    chunks = _make_sample_chunks()
    embedder = _DeterministicEmbedder()
    index_dir = tmp_path / "index"

    # First build embeds all 4 chunks
    rep1 = build_hybrid_index(chunks, index_dir, embedder, use_cache=True)
    assert rep1.total_chunks == 4
    assert rep1.newly_embedded == 4
    assert rep1.cached_hits == 0
    assert embedder.doc_calls == 1

    # Second build hits SQLite cache with 0 API calls!
    rep2 = build_hybrid_index(chunks, index_dir, embedder, use_cache=True)
    assert rep2.cached_hits == 4
    assert rep2.newly_embedded == 0
    assert embedder.doc_calls == 1

    # Verify Chinese tokenization keeps financial terms
    toks = tokenize_zh("安克创新2025年报归母净利润与海外仓毛利率")
    assert "安克创新" in toks
    assert "归母净利润" in toks
    assert "海外仓" in toks

    store = IndexStore(index_dir)
    store.load()
    bm25 = BM25Index.load(index_dir / "bm25.pkl")
    retriever = HybridRetriever(store=store, bm25=bm25, embedder=embedder, reranker=_FakeReranker())

    # Single-company semi-annual query must NOT pull annual report chunk
    req_semi = QARequest(question="安克创新2026半年报营业收入和亚马逊占比是多少？")
    llm = _FakeLLM("安克创新 2026 半年报营业收入为 160.00 亿元，亚马逊占比 51.0% [1]。")
    engine = QAEngine(retriever=retriever, llm=llm)
    resp = engine.answer(req_semi)

    assert resp.mode == RetrievalMode.SINGLE_COMPANY
    assert resp.resolved_report_type == "semi_annual"
    assert len(resp.citations) == 1
    assert resp.citations[0].report_type == ReportType.SEMI_ANNUAL
    assert resp.citations[0].cited is True
    assert resp.usage is not None
    assert resp.usage.total_tokens == 1380

    # Multi-company query guarantees balanced coverage across companies
    req_multi = QARequest(
        question="对比安克创新、乐歌股份、焦点科技2025年报毛利率和业务亮点",
        per_company_k=1,
    )
    resp_multi = engine.answer(req_multi)
    assert resp_multi.mode == RetrievalMode.MULTI_COMPANY
    returned_companies = {c.company for c in resp_multi.citations}
    assert returned_companies == {"安克创新", "乐歌股份", "焦点科技"}

    # Verify prompt builder and citation extraction
    msgs = build_qa_messages("测试", [], mode=RetrievalMode.PANORAMIC)
    assert len(msgs) == 2
    assert extract_cited_indices("结论见 [1]、[2, 3] 和 [99]。", max_index=3) == {1, 2, 3}


def test_real_hybrid_index_if_present_is_complete_and_searchable() -> None:
    index_dir = Path(__file__).resolve().parent.parent / "data" / "index"
    store = IndexStore(index_dir)
    bm25_path = index_dir / "bm25.pkl"
    if not (store.exists() and bm25_path.is_file()):
        return

    store.load()
    bm25 = BM25Index.load(bm25_path)
    assert store.total_chunks == 12378
    assert store.dimensions == 1536
    assert bm25.size == store.total_chunks

    stats = store.get_company_report_stats()
    assert len(stats) == 10
    for entry in stats:
        rtypes = {r["report_type"] for r in entry["reports"]}
        assert rtypes == {"annual", "semi_annual"}, f"Incomplete reports for {entry['company']}"

    # Verify filtered BM25 + vector search work cleanly on real index without API calls.
    anker_annual_rows = store.filter_row_indices(companies=["安克创新"], report_type="annual")
    assert len(anker_annual_rows) == 729
    bm25_hits = bm25.search("营业收入 亚马逊 销售渠道", candidate_indices=anker_annual_rows, top_k=5)
    assert len(bm25_hits) == 5
    top_chunks = store.get_chunks_by_indices([r for r, _ in bm25_hits])
    assert all(c.company == "安克创新" and c.report_type == ReportType.ANNUAL for c in top_chunks.values())


def test_v2_report_type_regex_and_v1_compat() -> None:
    from finqa.rag.router import detect_report_type_in_text

    # v2 handles whitespace between year and "年" and guards against semi/quarterly
    assert detect_report_type_in_text("10 家公司 2025 年营收增速谁最快", v2=True) == "annual"
    assert detect_report_type_in_text("对比乐歌股份 2025 年报与 2026 半年报", v2=True) == "all"
    assert detect_report_type_in_text("2026 年上半年营收", v2=True) == "semi_annual"
    assert detect_report_type_in_text("安克创新 2027 年预计营收多少？", v2=True) == "all"
    assert detect_report_type_in_text("致欧科技 2026 年第三季度营收", v2=True) == "all"

    # v1 preserves legacy behavior (does not match "2025 年" with space)
    assert detect_report_type_in_text("10 家公司 2025 年营收增速谁最快", v2=False) == "all"
    assert detect_report_type_in_text("跨境通年报里提到的主要风险有哪些？", v2=False) == "annual"


def test_query_rewrite_expands_financial_synonyms() -> None:
    from finqa.rag.query_rewrite import expand_query

    expanded, added = expand_query("华凯易佰的收入主要来自哪些平台？")
    assert "分渠道" in added
    assert "Amazon" in added
    assert "Amazon" in expanded

    expanded2, added2 = expand_query("10 家公司 2025 年营收增速谁最快？")
    assert "主要会计数据和财务指标" in added2
    assert "本年比上年增减" in added2

    # Unmatched query stays unchanged
    raw, empty = expand_query("你好世界")
    assert raw == "你好世界"
    assert empty == []


def test_v2_section_prior_and_retrieval_modes(tmp_path: Path) -> None:
    from finqa.rag.pipeline_config import get_preset

    chunks = [
        DocumentChunk(
            chunk_id="kjt_note_risk",
            company="跨境通",
            stock_code="002640",
            business_model=BusinessModel.PLATFORM_SELLER,
            report_type=ReportType.ANNUAL,
            report_year=2025,
            report_title="跨境通2025年年度报告",
            section="第八节财务报告",
            subsection="十二、与金融工具相关的风险",
            page_start=150,
            page_end=150,
            chunk_type=ChunkType.TEXT,
            content="信用风险 流动性风险 市场风险 汇率风险 金融工具风险 风险 风险 风险",
        ),
        DocumentChunk(
            chunk_id="kjt_mgmt_risk",
            company="跨境通",
            stock_code="002640",
            business_model=BusinessModel.PLATFORM_SELLER,
            report_type=ReportType.ANNUAL,
            report_year=2025,
            report_title="跨境通2025年年度报告",
            section="第三节管理层讨论与分析",
            subsection="十一、公司未来发展的展望",
            page_start=24,
            page_end=24,
            chunk_type=ChunkType.TEXT,
            content="公司面临的风险和应对措施：宏观合规风险、人才流失风险、行业竞争加剧风险。",
        ),
        DocumentChunk(
            chunk_id="other_unrelated",
            company="安克创新",
            stock_code="300866",
            business_model=BusinessModel.OWN_BRAND,
            report_type=ReportType.ANNUAL,
            report_year=2025,
            report_title="安克创新2025年年度报告",
            section="第三节管理层讨论与分析",
            subsection="一、主要业务",
            page_start=10,
            page_end=10,
            chunk_type=ChunkType.TEXT,
            content="消费电子充电储能智能影音产品研发与全球销售。",
        ),
    ]
    embedder = _DeterministicEmbedder()
    query_call_count = 0
    orig_embed_query = embedder.embed_query

    def _counting_embed_query(text: str):
        nonlocal query_call_count
        query_call_count += 1
        return orig_embed_query(text)

    embedder.embed_query = _counting_embed_query  # type: ignore[method-assign]
    index_dir = tmp_path / "idx_prior"
    build_hybrid_index(chunks, index_dir, embedder)
    store = IndexStore(index_dir)
    store.load()
    bm25 = BM25Index.load(index_dir / "bm25.pkl")
    retriever = HybridRetriever(store=store, bm25=bm25, embedder=embedder)

    req = QARequest(question="跨境通年报里提到的主要风险有哪些？", top_k=2)
    plan = route_query(req, regex_v2=True)

    # With section_prior enabled, management section (1.3x) outranks financial report notes (0.7x)
    hits_sec, _ = retriever.retrieve(req.question, plan, config=get_preset("v2_section"))
    assert len(hits_sec) == 2
    assert hits_sec[0].chunk.chunk_id == "kjt_mgmt_risk"
    assert hits_sec[0].scores.prior_weight == 1.3
    assert hits_sec[1].scores.prior_weight == 0.7
    assert retriever.last_trace["section_prior_applied"] is True

    # bm25_only skips embed_query completely
    calls_before = query_call_count
    hits_bm25, tok_bm25 = retriever.retrieve(req.question, plan, config=get_preset("bm25_only"))
    assert len(hits_bm25) == 2
    assert tok_bm25 == 0
    assert query_call_count == calls_before
    assert all(h.scores.vec_score == 0.0 for h in hits_bm25)

    # vector_only skips BM25
    hits_vec, _ = retriever.retrieve(req.question, plan, config=get_preset("vector_only"))
    assert len(hits_vec) == 2
    assert all(h.scores.bm25_score == 0.0 for h in hits_vec)

    # v1 preset disables rewrite and section_prior
    hits_v1, _ = retriever.retrieve(req.question, plan, config=get_preset("v1"))
    assert all(h.scores.prior_weight == 1.0 for h in hits_v1)
    assert retriever.last_trace["rewrite_added"] == []
    assert retriever.last_trace["section_prior_applied"] is False


