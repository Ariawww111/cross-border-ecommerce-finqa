"""Core Pydantic data models for the financial report QA knowledge base."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class BusinessModel(str, Enum):
    """Business model classification tags for target cross-border e-commerce companies."""

    OWN_BRAND = "自有品牌"
    PLATFORM_SELLER = "平台型卖家"
    SERVICE_HYBRID = "服务型/复合型"
    B2B_PLATFORM = "B2B 平台"


class ReportType(str, Enum):
    """Financial report period type."""

    ANNUAL = "annual"
    SEMI_ANNUAL = "semi_annual"

    @property
    def label_zh(self) -> str:
        return "年报" if self == ReportType.ANNUAL else "半年报"

    @property
    def cninfo_category(self) -> str:
        return "category_ndbg_szsh" if self == ReportType.ANNUAL else "category_bndbg_szsh"


class ChunkType(str, Enum):
    """Content type of an indexed chunk."""

    TEXT = "text"
    TABLE = "table"


class RetrievalMode(str, Enum):
    """Query routing mode chosen for retrieval."""

    SINGLE_COMPANY = "single_company"
    MULTI_COMPANY = "multi_company"
    PANORAMIC = "panoramic"


class CompanyInfo(BaseModel):
    """Static metadata for a target listed company."""

    name: str
    stock_code: str = Field(pattern=r"^\d{6}$")
    exchange: Literal["SZSE", "SSE"] = "SZSE"
    board: str
    business_model: BusinessModel
    business_focus: str
    aliases: list[str] = Field(default_factory=list)

    @property
    def ts_code(self) -> str:
        suffix = "SZ" if self.exchange == "SZSE" else "SH"
        return f"{self.stock_code}.{suffix}"


class ReportRecord(BaseModel):
    """Manifest metadata for a downloaded financial report PDF."""

    company: str
    stock_code: str = Field(pattern=r"^\d{6}$")
    business_model: BusinessModel
    report_type: ReportType
    report_year: int = Field(ge=2000, le=2100)
    report_period: str = ""
    title: str
    announcement_time: str | None = None
    source_url: str | None = None
    file_path: str
    sha256: str | None = None
    page_count: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _populate_report_period(self) -> "ReportRecord":
        if not self.report_period:
            self.report_period = f"{self.report_year}{self.report_type.label_zh}"
        return self


class DocumentChunk(BaseModel):
    """Structured text or table chunk with full report provenance metadata."""

    chunk_id: str
    company: str
    stock_code: str = Field(pattern=r"^\d{6}$")
    business_model: BusinessModel
    report_type: ReportType
    report_year: int = Field(ge=2000, le=2100)
    report_period: str = ""
    report_title: str
    section: str
    subsection: str = ""
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    chunk_type: ChunkType
    content: str
    char_count: int | None = Field(default=None, ge=0)

    @field_validator("content")
    @classmethod
    def _content_not_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("chunk content must not be empty")
        return stripped

    @model_validator(mode="after")
    def _finalize_fields(self) -> "DocumentChunk":
        if self.page_end < self.page_start:
            raise ValueError("page_end must be greater than or equal to page_start")
        if not self.report_period:
            self.report_period = f"{self.report_year}{self.report_type.label_zh}"
        if self.char_count is None:
            self.char_count = len(self.content)
        return self

    @property
    def page_label(self) -> str:
        if self.page_start == self.page_end:
            return f"第{self.page_start}页"
        return f"第{self.page_start}~{self.page_end}页"

    def embedding_text(self) -> str:
        """Render metadata-enriched text used for vector embedding and BM25."""
        heading = f"{self.section} {self.subsection}".strip()
        return f"{self.company}({self.business_model.value}) {self.report_period} {heading}\n{self.content}"

    def citation_header(self, index: int) -> str:
        """Render standardized provenance header passed into the LLM prompt."""
        type_label = "表格" if self.chunk_type == ChunkType.TABLE else "正文"
        return (
            f"[{index}] 公司：{self.company}（{self.business_model.value}） | "
            f"报告：{self.report_period} | 章节：{self.section} | "
            f"页码：{self.page_label} | 类型：{type_label}"
        )


class RetrievalScores(BaseModel):
    """Score breakdown for hybrid retrieval transparency and evaluation."""

    vec_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    prior_weight: float = 1.0
    rerank_score: float | None = None


class RetrievedChunk(BaseModel):
    """Internal retrieval result pairing a chunk with its relevance scores."""

    chunk: DocumentChunk
    scores: RetrievalScores


class CitationItem(BaseModel):
    """Citation payload returned by the QA API and rendered in the UI."""

    index: int = Field(ge=1)
    chunk_id: str
    company: str
    stock_code: str
    business_model: BusinessModel
    report_type: ReportType
    report_year: int
    report_period: str
    section: str
    subsection: str = ""
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    chunk_type: ChunkType
    content: str
    cited: bool = False
    scores: RetrievalScores

    @classmethod
    def from_retrieved(
        cls,
        index: int,
        retrieved: RetrievedChunk,
        cited: bool = False,
    ) -> "CitationItem":
        c = retrieved.chunk
        return cls(
            index=index,
            chunk_id=c.chunk_id,
            company=c.company,
            stock_code=c.stock_code,
            business_model=c.business_model,
            report_type=c.report_type,
            report_year=c.report_year,
            report_period=c.report_period,
            section=c.section,
            subsection=c.subsection,
            page_start=c.page_start,
            page_end=c.page_end,
            chunk_type=c.chunk_type,
            content=c.content,
            cited=cited,
            scores=retrieved.scores,
        )


class QARequest(BaseModel):
    """Request payload for POST /api/qa."""

    question: str
    companies: list[str] | None = None
    business_models: list[BusinessModel] | None = None
    report_type: Literal["auto", "all", "annual", "semi_annual"] = "auto"
    top_k: int = Field(default=8, ge=1, le=40)
    per_company_k: int = Field(default=2, ge=1, le=10)
    use_rerank: bool = False
    enable_thinking: bool = False
    llm_model: str | None = None

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be empty")
        return stripped


class TokenUsage(BaseModel):
    """LLM / embedding token usage reported by the provider."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class QAResponse(BaseModel):
    """Response payload for POST /api/qa."""

    answer: str
    mode: RetrievalMode
    resolved_report_type: Literal["all", "annual", "semi_annual"]
    detected_companies: list[str] = Field(default_factory=list)
    detected_models: list[BusinessModel] = Field(default_factory=list)
    citations: list[CitationItem] = Field(default_factory=list)
    llm_model: str = ""
    enable_thinking: bool = False
    usage: TokenUsage | None = None
    latency_ms: int = Field(ge=0)
    trace: dict = Field(default_factory=dict)
