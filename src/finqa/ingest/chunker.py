"""Metadata-aware chunker for parsed financial report blocks (text & tables)."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Sequence

from finqa.ingest.pdf_parser import ParsedBlock, rows_to_markdown
from finqa.models import ChunkType, DocumentChunk, ReportRecord


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；\n])")


def _split_long_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split a long body text cleanly along paragraph/sentence boundaries with overlap."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []

    pieces = [p for p in _SENTENCE_SPLIT_RE.split(cleaned) if p]
    chunks: list[str] = []
    current = ""

    for piece in pieces:
        if len(piece) > max_chars:
            if current.strip():
                chunks.append(current.strip())
                current = ""
            # Hard-slice very long unbroken segment.
            step = max(1, max_chars - overlap)
            for start in range(0, len(piece), step):
                sub = piece[start : start + max_chars].strip()
                if sub:
                    chunks.append(sub)
            continue

        if current and len(current) + len(piece) > max_chars:
            chunks.append(current.strip())
            tail = current[-overlap:] if overlap > 0 else ""
            current = (tail + piece).lstrip()
        else:
            current += piece

    if current.strip():
        chunks.append(current.strip())
    return chunks


def _split_large_table(
    rows: Sequence[Sequence[str]],
    context_prefix: str,
    max_chars: int,
) -> list[str]:
    """Keep medium tables whole; split huge tables by row while repeating header & context."""
    full_md = rows_to_markdown(rows)
    prefix = f"{context_prefix.strip()}\n" if context_prefix.strip() else ""
    combined = f"{prefix}{full_md}".strip()
    if len(combined) <= max_chars or len(rows) <= 2:
        return [combined] if combined else []

    header = rows[0]
    data_rows = list(rows[1:])
    parts: list[str] = []
    batch: list[Sequence[str]] = []

    for row in data_rows:
        candidate_md = f"{prefix}{rows_to_markdown([header, *batch, row])}".strip()
        if batch and len(candidate_md) > max_chars:
            parts.append(f"{prefix}{rows_to_markdown([header, *batch])}".strip())
            batch = [row]
        else:
            batch.append(row)

    if batch:
        parts.append(f"{prefix}{rows_to_markdown([header, *batch])}".strip())
    return parts


def chunk_parsed_blocks(
    blocks: Sequence[ParsedBlock],
    report: ReportRecord,
    *,
    text_chunk_size: int = 750,
    text_overlap: int = 100,
    table_max_chars: int = 1500,
) -> list[DocumentChunk]:
    """Convert parsed text & table blocks into metadata-rich DocumentChunks."""
    chunks: list[DocumentChunk] = []
    seq = 0

    text_buf: list[str] = []
    buf_section = ""
    buf_subsection = ""
    buf_page_start = 1
    buf_page_end = 1

    def _emit_chunk(
        *,
        content: str,
        chunk_type: ChunkType,
        section: str,
        subsection: str,
        page_start: int,
        page_end: int,
    ) -> None:
        nonlocal seq
        stripped = content.strip()
        if not stripped:
            return
        seq += 1
        chunk_id = (
            f"{report.stock_code}_{report.report_year}_{report.report_type.value}"
            f"_p{page_start:03d}_c{seq:04d}"
        )
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                company=report.company,
                stock_code=report.stock_code,
                business_model=report.business_model,
                report_type=report.report_type,
                report_year=report.report_year,
                report_period=report.report_period,
                report_title=f"{report.company}{report.title}",
                section=section or "未分章节",
                subsection=subsection,
                page_start=page_start,
                page_end=max(page_start, page_end),
                chunk_type=chunk_type,
                content=stripped,
            )
        )

    def _flush_text_buffer() -> None:
        if not text_buf:
            return
        joined = "\n".join(text_buf).strip()
        for part in _split_long_text(joined, text_chunk_size, text_overlap):
            _emit_chunk(
                content=part,
                chunk_type=ChunkType.TEXT,
                section=buf_section,
                subsection=buf_subsection,
                page_start=buf_page_start,
                page_end=buf_page_end,
            )
        text_buf.clear()

    for blk in blocks:
        if blk.kind == "table":
            _flush_text_buffer()
            table_parts = (
                _split_large_table(blk.table_rows, blk.context_prefix, table_max_chars)
                if blk.table_rows
                else [f"{blk.context_prefix}\n{blk.text}".strip()]
            )
            for part in table_parts:
                _emit_chunk(
                    content=part,
                    chunk_type=ChunkType.TABLE,
                    section=blk.section,
                    subsection=blk.subsection,
                    page_start=blk.page_start,
                    page_end=blk.page_end,
                )
            continue

        # Text block: flush if crossing Level-1 section or sufficiently full at subsection change.
        current_len = sum(len(t) for t in text_buf)
        if text_buf and (
            blk.section != buf_section
            or (blk.subsection != buf_subsection and current_len >= text_chunk_size // 2)
            or (current_len + len(blk.text) > text_chunk_size and current_len >= text_chunk_size // 2)
        ):
            _flush_text_buffer()

        if not text_buf:
            buf_section = blk.section
            buf_subsection = blk.subsection
            buf_page_start = blk.page_start
            buf_page_end = blk.page_end
        else:
            buf_page_end = max(buf_page_end, blk.page_end)
            if blk.subsection and not buf_subsection:
                buf_subsection = blk.subsection
        text_buf.append(blk.text)

    _flush_text_buffer()
    return chunks


def save_chunks_jsonl(chunks: Sequence[DocumentChunk], path: Path) -> None:
    """Save chunks to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.model_dump_json() + "\n")


def load_chunks_jsonl(path: Path) -> list[DocumentChunk]:
    """Load DocumentChunk objects from a UTF-8 JSONL file."""
    if not path.is_file():
        return []
    chunks: list[DocumentChunk] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                chunks.append(DocumentChunk.model_validate(json.loads(stripped)))
    return chunks
