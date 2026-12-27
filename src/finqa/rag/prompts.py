"""Prompt templates and citation extraction for grounded financial report QA."""

from __future__ import annotations

import re
from typing import Sequence

from finqa.models import RetrievalMode, RetrievedChunk


SYSTEM_PROMPT = """你是一名严谨的中国 A 股跨境电商行业财务与投研分析师。请严格基于用户提供的上市公司财报召回片段回答问题，并遵守以下铁律：
1. **绝对忠实于原文**：所有财务数字、同比增速、占比与业务事实必须来自提供的召回片段，严禁凭记忆编造或推算未披露的数字。
2. **强制标注内联出处**：每条关键数据、指标与事实结论后必须紧跟对应的引用编号，例如 `[1]` 或 `[2][5]`（仅使用提供的编号范围）。
3. **严格区分年报与半年报口径**：每个片段均标注了 `2025年报`（全年）或 `2026半年报`（上半年）。回答时必须明确写出数据所属报告期，绝不可将半年报数字与年报数字混淆对比。
4. **核对金额单位**：仔细核对原文表格中的单位（元 / 万元 / 亿元），做跨公司对比时尽量换算或注明统一单位（如统一标明亿元或保留原文单位并注明）。
5. **诚实说明信息缺失**：若问题涉及的公司或指标在召回片段中未出现，请明确标注“召回片段未披露”，不要猜测补齐。
6. **结构化呈现**：涉及多家公司、多业务模式标签（自有品牌 / 平台型卖家 / 服务型/复合型 / B2B 平台）或多项指标对比时，优先使用清晰的 Markdown 表格呈现，并在表后给出简明分层结论。"""

_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*[,，、]\s*\d+)*)\]")


def build_qa_messages(
    question: str,
    retrieved: Sequence[RetrievedChunk],
    *,
    mode: RetrievalMode,
    max_context_chars: int = 28000,
    tool_block: str | None = None,
) -> list[dict[str, str]]:
    """Construct chat completion messages with numbered provenance headers."""
    context_blocks: list[str] = []
    used_chars = 0

    for idx, item in enumerate(retrieved, start=1):
        header = item.chunk.citation_header(idx)
        body = item.chunk.content
        block = f"{header}\n{body}"
        if context_blocks and used_chars + len(block) > max_context_chars:
            # Keep the block header + truncated body only if we still have headroom, else stop.
            remaining = max_context_chars - used_chars
            if remaining > 300:
                context_blocks.append(block[:remaining] + "\n...(片段已截断)")
            break
        context_blocks.append(block)
        used_chars += len(block)

    mode_hint = {
        RetrievalMode.SINGLE_COMPANY: "本次为单公司定向检索，请精准提取该公司对应报告期的数据与细节并附出处。",
        RetrievalMode.MULTI_COMPANY: "本次为多公司/按业务模式对比检索，请按公司与模式标签整理 Markdown 对比表并附出处。",
        RetrievalMode.PANORAMIC: "本次为全行业 10 家公司全景检索，请按公司（并标注业务模式标签与报告期）整理汇总表，明确标注已覆盖与未披露项。",
    }[mode]

    context_text = "\n\n---\n\n".join(context_blocks)
    tool_section = f"\n\n{tool_block}" if tool_block else ""
    user_prompt = (
        f"【检索模式提示】{mode_hint}{tool_section}\n\n"
        f"【财报召回片段（共 {len(context_blocks)} 条）】\n"
        f"{context_text}\n\n"
        f"【用户问题】\n{question}\n\n"
        f"请基于上述召回片段作答，确保每条关键事实与数字后紧跟 `[编号]` 引用标注："
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def extract_cited_indices(answer: str, max_index: int) -> set[int]:
    """Extract valid 1-based citation numbers referenced in the LLM answer."""
    cited: set[int] = set()
    for match in _CITATION_GROUP_RE.finditer(answer):
        group = match.group(1)
        for num_str in re.split(r"[,，、\s]+", group):
            if not num_str.isdigit():
                continue
            num = int(num_str)
            if 1 <= num <= max_index:
                cited.add(num)
    return cited
