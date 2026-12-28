"""Token pricing table (RMB per 1M tokens) for DashScope models used in evaluation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPrice:
    """Input/output RMB price per 1,000,000 tokens."""

    input_per_m: float
    output_per_m: float
    is_estimate: bool = False


# Prices in RMB / 1M tokens. qwen3.8-flash and qwen-max come from docs/TECH_DESIGN.md;
# other models are DashScope standard published/estimated rates.
MODEL_PRICES: dict[str, ModelPrice] = {
    "qwen3.8-flash": ModelPrice(input_per_m=0.80, output_per_m=2.70, is_estimate=False),
    "qwen-flash": ModelPrice(input_per_m=0.80, output_per_m=2.70, is_estimate=True),
    "qwen-plus": ModelPrice(input_per_m=0.80, output_per_m=2.00, is_estimate=True),
    "qwen-max": ModelPrice(input_per_m=2.40, output_per_m=9.60, is_estimate=False),
    "qwen3-max": ModelPrice(input_per_m=2.40, output_per_m=9.60, is_estimate=True),
    "qwen-turbo": ModelPrice(input_per_m=0.30, output_per_m=0.60, is_estimate=True),
    # DeepSeek standard peak rates (RMB / 1M tokens, cache miss; off-peak is 50% off)
    "deepseek-flash": ModelPrice(input_per_m=2.00, output_per_m=8.00, is_estimate=False),
    "deepseek-v4.1-flash-1214": ModelPrice(input_per_m=2.00, output_per_m=8.00, is_estimate=False),
    "text-embedding-v2": ModelPrice(input_per_m=0.50, output_per_m=0.00, is_estimate=False),
    "text-embedding-async-v2": ModelPrice(input_per_m=0.50, output_per_m=0.00, is_estimate=False),
}


def get_model_price(model_name: str) -> ModelPrice:
    """Resolve price by exact match or prefix match; defaults to qwen-plus estimate."""
    key = (model_name or "").strip().lower()
    if key in MODEL_PRICES:
        return MODEL_PRICES[key]
    for prefix in (
        "qwen3.8-flash",
        "qwen-max",
        "qwen3-max",
        "qwen-plus",
        "qwen-turbo",
        "qwen-flash",
        "deepseek-flash",
        "deepseek-v4.1-flash",
    ):
        if key.startswith(prefix):
            return MODEL_PRICES.get(prefix, MODEL_PRICES["deepseek-flash"])
    if "max" in key:
        return ModelPrice(input_per_m=2.40, output_per_m=9.60, is_estimate=True)
    if "plus" in key:
        return ModelPrice(input_per_m=0.80, output_per_m=2.00, is_estimate=True)
    return ModelPrice(input_per_m=0.80, output_per_m=2.70, is_estimate=True)


def estimate_cost_rmb(model_name: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Return estimated cost in RMB for a given token count."""
    price = get_model_price(model_name)
    cost = (prompt_tokens / 1_000_000.0) * price.input_per_m + (
        completion_tokens / 1_000_000.0
    ) * price.output_per_m
    return round(cost, 6)
