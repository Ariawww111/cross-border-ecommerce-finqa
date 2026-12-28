"""Unit tests for finqa.config (company registry, tags, and DashScope settings)."""

from pathlib import Path

from finqa.config import (
    BUSINESS_MODEL_KEYWORDS,
    COMPANIES,
    COMPANY_BY_CODE,
    COMPANY_BY_NAME,
    DEFAULT_DASHSCOPE_BASE_URL,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_MODEL,
    get_companies_by_model,
    get_company,
    load_settings,
)
from finqa.models import BusinessModel


def test_target_companies_registry_completeness() -> None:
    assert len(COMPANIES) == 10
    assert len(COMPANY_BY_NAME) == 10
    assert len(COMPANY_BY_CODE) == 10

    # Verify all 4 business model buckets have expected companies.
    assert {c.name for c in get_companies_by_model(BusinessModel.OWN_BRAND)} == {
        "安克创新",
        "赛维时代",
        "致欧科技",
        "巨星科技",
    }
    assert {c.name for c in get_companies_by_model(BusinessModel.PLATFORM_SELLER)} == {
        "华凯易佰",
        "跨境通",
        "吉宏股份",
    }
    assert {c.name for c in get_companies_by_model(BusinessModel.SERVICE_HYBRID)} == {
        "乐歌股份",
        "三态股份",
    }
    assert {c.name for c in get_companies_by_model(BusinessModel.B2B_PLATFORM)} == {
        "焦点科技",
    }

    for model in BusinessModel:
        assert model in BUSINESS_MODEL_KEYWORDS
        assert len(BUSINESS_MODEL_KEYWORDS[model]) >= 1


def test_get_company_by_name_code_and_alias() -> None:
    anker = get_company("安克创新")
    assert anker is not None
    assert anker.stock_code == "300866"
    assert anker.ts_code == "300866.SZ"

    assert get_company("300866") == anker
    assert get_company("300866.SZ") == anker
    assert get_company("anker") == anker
    assert get_company("中国制造网") == get_company("焦点科技")
    assert get_company("Loctek") == get_company("乐歌股份")
    assert get_company("不存在的公司") is None
    assert get_company("   ") is None


def test_load_settings_defaults_to_dashscope() -> None:
    settings = load_settings(environ={})
    assert settings.llm_base_url == DEFAULT_DASHSCOPE_BASE_URL
    assert settings.llm_model == "qwen3.8-flash"
    assert settings.llm_model == DEFAULT_LLM_MODEL
    assert settings.embedding_base_url == DEFAULT_DASHSCOPE_BASE_URL
    assert settings.embedding_model == "text-embedding-async-v2"
    assert settings.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert settings.is_async_embedding is True
    assert settings.effective_query_embedding_model == "text-embedding-v2"
    assert settings.embedding_dimensions == 1536
    assert settings.embedding_batch_size == 10
    assert settings.effective_embedding_batch_size == 10
    assert settings.llm_configured is False
    assert settings.embedding_configured is False
    assert settings.rerank_enabled is False


def test_load_settings_caps_dashscope_embedding_batch_size() -> None:
    settings = load_settings(
        environ={
            "LLM_API_KEY": "sk-real-secret-key-123",
            "EMBEDDING_BATCH_SIZE": "32",
        }
    )
    assert settings.llm_configured is True
    # Embedding key falls back to LLM key when omitted.
    assert settings.embedding_configured is True
    assert settings.embedding_api_key == "sk-real-secret-key-123"
    # DashScope compatible-mode caps batch size at 10.
    assert settings.effective_embedding_batch_size == 10


def test_load_settings_placeholder_key_and_custom_provider(tmp_path: Path) -> None:
    settings = load_settings(
        environ={
            "LLM_API_KEY": "sk-your-dashscope-api-key",
            "EMBEDDING_BASE_URL": "https://api.example.com/v1",
            "EMBEDDING_API_KEY": "sk-custom-embed-key",
            "EMBEDDING_BATCH_SIZE": "24",
            "RERANK_BASE_URL": "https://api.example.com/v1/rerank",
            "RERANK_API_KEY": "sk-rerank-key",
            "RERANK_MODEL": "BAAI/bge-reranker-v2-m3",
            "DATA_DIR": str(tmp_path / "custom_data"),
        }
    )
    assert settings.llm_configured is False
    assert settings.embedding_configured is True
    assert settings.effective_embedding_batch_size == 24
    assert settings.rerank_enabled is True
    assert settings.pdfs_dir == tmp_path / "custom_data" / "pdfs"
    assert settings.manifest_path == tmp_path / "custom_data" / "pdfs" / "manifest.json"


def test_deepseek_credential_routing_and_pricing() -> None:
    from finqa.config import DEFAULT_DEEPSEEK_BASE_URL
    from finqa.eval.pricing import estimate_cost_rmb, get_model_price

    settings = load_settings(
        environ={
            "LLM_API_KEY": "sk-dashscope-key",
            "DEEPSEEK_API_KEY": "sk-deepseek-real-key",
        }
    )
    assert settings.deepseek_configured is True
    assert settings.resolve_llm_credentials("deepseek-flash") == (
        DEFAULT_DEEPSEEK_BASE_URL,
        "sk-deepseek-real-key",
        "deepseek-flash",
    )
    # Non-deepseek models (including qwen-max judge) stay on DashScope.
    assert settings.resolve_llm_credentials("qwen-max") == (
        DEFAULT_DASHSCOPE_BASE_URL,
        "sk-dashscope-key",
        "qwen-max",
    )

    # Without a real DeepSeek key, deepseek-flash falls back to default LLM provider.
    fallback = load_settings(
        environ={
            "LLM_API_KEY": "sk-dashscope-key",
            "DEEPSEEK_API_KEY": "sk-your-deepseek-api-key",
        }
    )
    assert fallback.deepseek_configured is False
    assert fallback.resolve_llm_credentials("deepseek-flash")[0] == DEFAULT_DASHSCOPE_BASE_URL

    price = get_model_price("deepseek-flash")
    assert price.input_per_m == 2.00
    assert price.output_per_m == 8.00
    assert estimate_cost_rmb("deepseek-flash", 500_000, 100_000) == 1.8
