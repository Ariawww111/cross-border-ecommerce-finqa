"""Application configuration, DashScope defaults, and target company registry."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from finqa.models import BusinessModel, CompanyInfo


REPO_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_LLM_MODEL = "qwen3.8-flash"
DEFAULT_EMBEDDING_MODEL = "text-embedding-async-v2"
DEFAULT_EMBEDDING_DIMENSIONS = 1536
DEFAULT_EMBEDDING_BATCH_SIZE = 10
DASHSCOPE_MAX_EMBEDDING_BATCH_SIZE = 10

_PLACEHOLDER_KEY_PREFIXES = ("sk-your-", "your_", "replace_", "changeme")


COMPANIES: tuple[CompanyInfo, ...] = (
    CompanyInfo(
        name="安克创新",
        stock_code="300866",
        exchange="SZSE",
        board="深交所创业板",
        business_model=BusinessModel.OWN_BRAND,
        business_focus="消费电子品牌出海（充电/音频/智能家居）",
        aliases=["安克", "Anker", "安克创新科技股份有限公司"],
    ),
    CompanyInfo(
        name="赛维时代",
        stock_code="301381",
        exchange="SZSE",
        board="深交所创业板",
        business_model=BusinessModel.OWN_BRAND,
        business_focus="品牌化服饰配饰跨境 B2C",
        aliases=["赛维", "赛维时代科技股份有限公司"],
    ),
    CompanyInfo(
        name="致欧科技",
        stock_code="301376",
        exchange="SZSE",
        board="深交所创业板",
        business_model=BusinessModel.OWN_BRAND,
        business_focus="线上家居品牌出海（家具/宠物/庭院）",
        aliases=["致欧", "致欧家居", "致欧家居科技股份有限公司"],
    ),
    CompanyInfo(
        name="巨星科技",
        stock_code="002444",
        exchange="SZSE",
        board="深交所主板",
        business_model=BusinessModel.OWN_BRAND,
        business_focus="工具五金品牌出海（自有品牌 + ODM/跨境渠道）",
        aliases=["巨星", "杭州巨星科技股份有限公司"],
    ),
    CompanyInfo(
        name="华凯易佰",
        stock_code="300592",
        exchange="SZSE",
        board="深交所创业板",
        business_model=BusinessModel.PLATFORM_SELLER,
        business_focus="泛品 + 精品跨境电商及亿迈生态",
        aliases=["易佰", "易佰网络", "华凯易佰科技股份有限公司"],
    ),
    CompanyInfo(
        name="跨境通",
        stock_code="002640",
        exchange="SZSE",
        board="深交所主板",
        business_model=BusinessModel.PLATFORM_SELLER,
        business_focus="跨境出口（自营站/第三方平台）与进口电商",
        aliases=["跨境通宝", "飒芙", "跨境通宝电子商务股份有限公司"],
    ),
    CompanyInfo(
        name="吉宏股份",
        stock_code="002803",
        exchange="SZSE",
        board="深交所主板",
        business_model=BusinessModel.PLATFORM_SELLER,
        business_focus="东南亚/东北亚社交电商 + 包装业务",
        aliases=["吉宏", "厦门吉宏科技股份有限公司"],
    ),
    CompanyInfo(
        name="乐歌股份",
        stock_code="300729",
        exchange="SZSE",
        board="深交所创业板",
        business_model=BusinessModel.SERVICE_HYBRID,
        business_focus="人体工学自有品牌 + 公共海外仓服务",
        aliases=["乐歌", "Loctek", "乐歌人体工学科技股份有限公司"],
    ),
    CompanyInfo(
        name="三态股份",
        stock_code="301558",
        exchange="SZSE",
        board="深交所创业板",
        business_model=BusinessModel.SERVICE_HYBRID,
        business_focus="跨境电商零售 + 跨境物流服务",
        aliases=["三态", "三态速递", "深圳市三态电子商务股份有限公司"],
    ),
    CompanyInfo(
        name="焦点科技",
        stock_code="002315",
        exchange="SZSE",
        board="深交所主板",
        business_model=BusinessModel.B2B_PLATFORM,
        business_focus="中国制造网（B2B 跨境外贸平台）及 AI 服务",
        aliases=["焦点", "中国制造网", "Made-in-China", "焦点科技股份有限公司"],
    ),
)

COMPANY_BY_NAME: dict[str, CompanyInfo] = {c.name: c for c in COMPANIES}
COMPANY_BY_CODE: dict[str, CompanyInfo] = {c.stock_code: c for c in COMPANIES}
COMPANY_NAMES: tuple[str, ...] = tuple(c.name for c in COMPANIES)

BUSINESS_MODEL_KEYWORDS: dict[BusinessModel, tuple[str, ...]] = {
    BusinessModel.OWN_BRAND: ("自有品牌", "品牌出海", "品牌型", "品牌类"),
    BusinessModel.PLATFORM_SELLER: ("平台型卖家", "平台卖家", "铺货", "泛品", "社交电商"),
    BusinessModel.SERVICE_HYBRID: ("服务型/复合型", "服务型", "复合型", "海外仓服务", "跨境物流服务"),
    BusinessModel.B2B_PLATFORM: ("B2B 平台", "B2B平台", "B2B", "外贸平台"),
}


def get_company(identifier: str) -> CompanyInfo | None:
    """Look up a company by canonical name, 6-digit stock code, ts_code, or alias."""
    raw = identifier.strip()
    if not raw:
        return None
    if raw in COMPANY_BY_NAME:
        return COMPANY_BY_NAME[raw]

    code = raw.upper().removesuffix(".SZ").removesuffix(".SH")
    if code in COMPANY_BY_CODE:
        return COMPANY_BY_CODE[code]

    lowered = raw.lower()
    for company in COMPANIES:
        if company.name.lower() == lowered:
            return company
        for alias in company.aliases:
            if alias.lower() == lowered:
                return company
    return None


def get_companies_by_model(model: BusinessModel | str) -> list[CompanyInfo]:
    """Return all companies belonging to the specified business model tag."""
    target = model if isinstance(model, BusinessModel) else BusinessModel(model)
    return [c for c in COMPANIES if c.business_model == target]


def _is_real_api_key(key: str) -> bool:
    cleaned = key.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    return not any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_KEY_PREFIXES)


class AppSettings(BaseModel):
    """Runtime settings loaded from environment variables / .env file."""

    llm_base_url: str = DEFAULT_DASHSCOPE_BASE_URL
    llm_api_key: str = ""
    llm_model: str = DEFAULT_LLM_MODEL
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=2048, ge=128, le=32768)
    llm_enable_thinking: bool = False

    embedding_base_url: str = DEFAULT_DASHSCOPE_BASE_URL
    embedding_api_key: str = ""
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    query_embedding_model: str = ""
    embedding_dimensions: int = Field(default=DEFAULT_EMBEDDING_DIMENSIONS, ge=64, le=4096)
    embedding_batch_size: int = Field(default=DEFAULT_EMBEDDING_BATCH_SIZE, ge=1, le=64)

    rerank_base_url: str = ""
    rerank_api_key: str = ""
    rerank_model: str = ""

    deepseek_base_url: str = DEFAULT_DEEPSEEK_BASE_URL
    deepseek_api_key: str = ""

    data_dir: Path = Field(default_factory=lambda: REPO_ROOT / "data")

    @property
    def is_async_embedding(self) -> bool:
        return "async" in self.embedding_model.lower()

    @property
    def effective_query_embedding_model(self) -> str:
        """Pair async batch document models with their same-space synchronous query model."""
        if self.query_embedding_model.strip():
            return self.query_embedding_model.strip()
        if "-async-" in self.embedding_model:
            return self.embedding_model.replace("-async-", "-")
        return self.embedding_model

    @property
    def dashscope_api_base(self) -> str:
        """Native DashScope REST API base URL (/api/v1) derived from embedding_base_url."""
        base = self.embedding_base_url.strip().rstrip("/")
        if "/compatible-mode/v1" in base:
            return base.split("/compatible-mode/v1")[0] + "/api/v1"
        if base.endswith("/api/v1"):
            return base
        return "https://dashscope.aliyuncs.com/api/v1"

    @property
    def effective_embedding_batch_size(self) -> int:
        """Enforce DashScope compatible-mode batch_size <= 10 to prevent HTTP 400."""
        if "dashscope.aliyuncs.com" in self.embedding_base_url.lower():
            return min(self.embedding_batch_size, DASHSCOPE_MAX_EMBEDDING_BATCH_SIZE)
        return self.embedding_batch_size

    @property
    def llm_configured(self) -> bool:
        return _is_real_api_key(self.llm_api_key)

    @property
    def deepseek_configured(self) -> bool:
        return _is_real_api_key(self.deepseek_api_key)

    def resolve_llm_credentials(self, model_name: str | None = None) -> tuple[str, str, str]:
        """Return (base_url, api_key, model) routing deepseek-* models to DeepSeek API when configured."""
        target_model = (model_name or self.llm_model).strip() or self.llm_model
        if "deepseek" in target_model.lower() and self.deepseek_configured:
            return self.deepseek_base_url, self.deepseek_api_key, target_model
        return self.llm_base_url, self.llm_api_key, target_model

    @property
    def embedding_configured(self) -> bool:
        return _is_real_api_key(self.embedding_api_key)

    @property
    def rerank_enabled(self) -> bool:
        return (
            bool(self.rerank_base_url.strip())
            and bool(self.rerank_model.strip())
            and _is_real_api_key(self.rerank_api_key)
        )

    @property
    def pdfs_dir(self) -> Path:
        return self.data_dir / "pdfs"

    @property
    def parsed_dir(self) -> Path:
        return self.data_dir / "parsed"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def eval_outputs_dir(self) -> Path:
        return self.data_dir / "eval_outputs"

    @property
    def manifest_path(self) -> Path:
        return self.pdfs_dir / "manifest.json"


def _resolve_data_dir(raw_path: str | None) -> Path:
    if not raw_path:
        return REPO_ROOT / "data"
    path = Path(raw_path)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def load_settings(
    env_file: Path | str | None = None,
    *,
    environ: dict[str, str] | None = None,
) -> AppSettings:
    """Load settings from optional .env file and environment variables."""
    if environ is None:
        if env_file is not None:
            load_dotenv(env_file, override=False)
        else:
            default_env = REPO_ROOT / ".env"
            if default_env.is_file():
                load_dotenv(default_env, override=False)
        env = dict(os.environ)
    else:
        env = dict(environ)

    llm_api_key = env.get("LLM_API_KEY", "").strip()
    embedding_api_key = env.get("EMBEDDING_API_KEY", "").strip() or llm_api_key

    return AppSettings(
        llm_base_url=env.get("LLM_BASE_URL", DEFAULT_DASHSCOPE_BASE_URL).strip()
        or DEFAULT_DASHSCOPE_BASE_URL,
        llm_api_key=llm_api_key,
        llm_model=env.get("LLM_MODEL", DEFAULT_LLM_MODEL).strip() or DEFAULT_LLM_MODEL,
        llm_temperature=float(env.get("LLM_TEMPERATURE", "0.1")),
        llm_max_tokens=int(env.get("LLM_MAX_TOKENS", "2048")),
        llm_enable_thinking=env.get("LLM_ENABLE_THINKING", "false").strip().lower()
        in ("1", "true", "yes", "on"),
        embedding_base_url=env.get("EMBEDDING_BASE_URL", DEFAULT_DASHSCOPE_BASE_URL).strip()
        or DEFAULT_DASHSCOPE_BASE_URL,
        embedding_api_key=embedding_api_key,
        embedding_model=env.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
        or DEFAULT_EMBEDDING_MODEL,
        query_embedding_model=env.get("QUERY_EMBEDDING_MODEL", "").strip(),
        embedding_dimensions=int(
            env.get("EMBEDDING_DIMENSIONS", str(DEFAULT_EMBEDDING_DIMENSIONS))
        ),
        embedding_batch_size=int(
            env.get("EMBEDDING_BATCH_SIZE", str(DEFAULT_EMBEDDING_BATCH_SIZE))
        ),
        rerank_base_url=env.get("RERANK_BASE_URL", "").strip(),
        rerank_api_key=env.get("RERANK_API_KEY", "").strip(),
        rerank_model=env.get("RERANK_MODEL", "").strip(),
        deepseek_base_url=env.get("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL).strip()
        or DEFAULT_DEEPSEEK_BASE_URL,
        deepseek_api_key=env.get("DEEPSEEK_API_KEY", "").strip(),
        data_dir=_resolve_data_dir(env.get("DATA_DIR")),
    )
