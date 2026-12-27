"""Switchable V1/V2 RAG pipeline configuration and ablation presets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class PipelineConfig:
    """Feature switches controlling retrieval, routing, and tool-calling behavior."""

    name: str
    retrieval_mode: Literal["hybrid", "vector", "bm25"] = "hybrid"
    report_regex_v2: bool = False
    query_rewrite: bool = False
    section_prior: bool = False
    metrics_tool: bool = False


PRESETS: dict[str, PipelineConfig] = {
    "vector_only": PipelineConfig(
        name="vector_only",
        retrieval_mode="vector",
    ),
    "bm25_only": PipelineConfig(
        name="bm25_only",
        retrieval_mode="bm25",
    ),
    "v1": PipelineConfig(
        name="v1",
        retrieval_mode="hybrid",
    ),
    "v2_rewrite": PipelineConfig(
        name="v2_rewrite",
        retrieval_mode="hybrid",
        report_regex_v2=True,
        query_rewrite=True,
    ),
    "v2_section": PipelineConfig(
        name="v2_section",
        retrieval_mode="hybrid",
        report_regex_v2=True,
        query_rewrite=True,
        section_prior=True,
    ),
    "v2_full": PipelineConfig(
        name="v2_full",
        retrieval_mode="hybrid",
        report_regex_v2=True,
        query_rewrite=True,
        section_prior=True,
        metrics_tool=True,
    ),
}


def get_preset(name: str) -> PipelineConfig:
    """Return a named PipelineConfig preset or raise ValueError if unknown."""
    key = name.strip().lower()
    if key not in PRESETS:
        valid = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown pipeline preset '{name}'. Valid presets: {valid}")
    return PRESETS[key]
