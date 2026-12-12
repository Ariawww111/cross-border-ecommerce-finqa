"""Structured PDF parser for A-share annual & semi-annual reports.

Combines PyMuPDF (fast TOC & non-table body text blocks) with pdfplumber
(accurate ruled table extraction) to restore tables by row/column, handle
multi-row merged headers, deduplicate body text inside tables, stitch
cross-page tables, and track section/subsection/page provenance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Literal, Sequence

import pdfplumber
import pymupdf


BBox = tuple[float, float, float, float]

_SECTION_L1_RE = re.compile(r"^第[一二三四五六七八九十百]+节\s*\S+")
_SECTION_L2_RE = re.compile(r"^[一二三四五六七八九十]+、\s*\S+")
_PURE_PAGE_NUM_RE = re.compile(r"^[-—\s]*\d{1,4}[-—\s]*$|^第\s*\d+\s*页(?:\s*/\s*共\s*\d+\s*页)?$")
_RUNNING_HEADER_RE = re.compile(r"(?:年度报告|半年度报告)(?:全文)?\s*$")
_UNIT_LINE_RE = re.compile(r"(?:单位|币种)\s*[：:]")
_NUMERIC_TOKEN_RE = re.compile(r"^[\s\-+¥￥$]*\d[\d,.\s]*%?$")
_SUBTOTAL_KEYWORDS = ("小计", "合计", "总计", "汇总")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


@dataclass
class PageElement:
    """Raw ordered element (text block or table) extracted from a single PDF page."""

    kind: Literal["text", "table"]
    page_num: int
    bbox: BBox
    text: str = ""
    raw_rows: list[list[str | None]] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    section: str = ""
    subsection: str = ""


@dataclass
class ParsedBlock:
    """Logical document block after cross-page table stitching and context attachment."""

    kind: Literal["text", "table"]
    section: str
    subsection: str
    page_start: int
    page_end: int
    text: str = ""
    table_rows: list[list[str]] = field(default_factory=list)
    context_prefix: str = ""


def _join_wrapped_lines(raw: str) -> str:
    """Join soft line breaks inside a cell/paragraph without inserting spaces inside Chinese words."""
    lines = [line.strip() for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    lines = [line for line in lines if line]
    if not lines:
        return ""
    result = lines[0]
    for nxt in lines[1:]:
        prev_char = result[-1]
        next_char = nxt[0]
        if _CJK_RE.match(prev_char) or _CJK_RE.match(next_char) or prev_char in "（([【-—/":
            result += nxt
        else:
            result += " " + nxt
    return result


def clean_cell_text(cell: str | None) -> str:
    """Normalize a table cell value for Markdown table output."""
    if cell is None:
        return ""
    text = _join_wrapped_lines(str(cell))
    text = re.sub(r"[ \t]+", " ", text).strip()
    # Escape pipe characters so Markdown columns stay aligned.
    text = text.replace("|", "\\|")
    return text


def _is_numeric_like(value: str) -> bool:
    v = value.strip()
    if not v or v in ("-", "—", "--", "不适用", "N/A"):
        return False
    return bool(_NUMERIC_TOKEN_RE.match(v))


def _looks_like_subheader_row(row0: Sequence[str | None], row1: Sequence[str | None]) -> bool:
    """Detect whether row1 is the second row of a 2-row merged table header."""
    cleaned0 = [clean_cell_text(c) for c in row0]
    cleaned1 = [clean_cell_text(c) for c in row1]
    if not any(cleaned1):
        return False

    # If row1 already contains numeric financial figures, it is a data row.
    if any(_is_numeric_like(c) for c in cleaned1):
        return False

    # Require horizontal merge in row0 (a None cell) OR vertical merge in row1 (a None cell).
    has_row0_merge = any(c is None for c in row0)
    has_row1_vertical_merge = any(c is None for c in row1)
    if not (has_row0_merge or has_row1_vertical_merge):
        return False

    # Avoid misclassifying a section divider row inside a table (e.g. ['分行业', None, None, ...])
    # as a subheader row: subheaders typically fill cells under merged parent columns (col >= 1).
    non_empty_after_col0 = sum(1 for c in cleaned1[1:] if c)
    return non_empty_after_col0 >= 2


def _merge_two_header_rows(row0: Sequence[str | None], row1: Sequence[str | None]) -> list[str]:
    """Flatten a 2-row merged header into a clean, self-describing single header row."""
    ncols = max(len(row0), len(row1))
    r0 = list(row0) + [None] * (ncols - len(row0))
    r1 = list(row1) + [None] * (ncols - len(row1))

    # Forward-fill horizontal merges (None cells) in row0.
    parent: list[str] = []
    last_parent = ""
    for raw_cell in r0:
        if raw_cell is None:
            parent.append(last_parent)
        else:
            val = clean_cell_text(raw_cell)
            parent.append(val)
            last_parent = val

    merged: list[str] = []
    for p_val, sub_raw in zip(parent, r1):
        sub_val = clean_cell_text(sub_raw)
        if p_val and sub_val and p_val != sub_val:
            merged.append(f"{p_val}-{sub_val}")
        else:
            merged.append(sub_val or p_val)
    return merged


def _is_section_divider_row(cleaned_row: Sequence[str]) -> bool:
    """True when only col 0 has text and all remaining columns are empty (e.g. '分产品')."""
    if len(cleaned_row) < 2:
        return False
    return bool(cleaned_row[0]) and all(not c for c in cleaned_row[1:])


def normalize_table_rows(raw_rows: Sequence[Sequence[str | None]]) -> list[list[str]]:
    """Clean, unmerge 2-row headers, and safely forward-fill leading vertical merges."""
    if not raw_rows:
        return []

    ncols = max(len(r) for r in raw_rows)
    if ncols == 0:
        return []

    padded_raw: list[list[str | None]] = []
    for r in raw_rows:
        row = list(r) + [None] * (ncols - len(r))
        if any(clean_cell_text(c) for c in row):
            padded_raw.append(row)

    if not padded_raw:
        return []

    normalized: list[list[str]] = []
    start_idx = 0
    if len(padded_raw) >= 2 and _looks_like_subheader_row(padded_raw[0], padded_raw[1]):
        normalized.append(_merge_two_header_rows(padded_raw[0], padded_raw[1]))
        start_idx = 2
    else:
        normalized.append([clean_cell_text(c) for c in padded_raw[0]])
        start_idx = 1

    # Process data rows with conservative vertical forward-fill on merged leading category columns.
    prev_data_row: list[str] | None = None
    max_category_cols = min(2, max(0, ncols - 2))

    for raw_row in padded_raw[start_idx:]:
        cleaned = [clean_cell_text(c) for c in raw_row]
        is_divider = _is_section_divider_row(cleaned)
        if is_divider:
            normalized.append(cleaned)
            prev_data_row = None
            continue

        row_text_joined = "".join(cleaned)
        is_subtotal = any(kw in row_text_joined for kw in _SUBTOTAL_KEYWORDS)

        if prev_data_row is not None and max_category_cols > 0:
            for col_idx in range(max_category_cols):
                if raw_row[col_idx] is None and not cleaned[col_idx]:
                    # Only fill if there is non-empty content to the right AND previous cell wasn't subtotal.
                    has_right_value = any(cleaned[col_idx + 1 :])
                    prev_val = prev_data_row[col_idx]
                    prev_is_subtotal = any(kw in prev_val for kw in _SUBTOTAL_KEYWORDS)
                    if has_right_value and prev_val and not prev_is_subtotal:
                        # For subtotal rows, only carry col 0 (e.g. '线上' -> '线上收入小计').
                        if not is_subtotal or col_idx == 0:
                            cleaned[col_idx] = prev_val

        normalized.append(cleaned)
        prev_data_row = None if is_subtotal else cleaned

    # Drop columns that are completely empty across all rows.
    keep_cols = [
        c_idx for c_idx in range(ncols) if any(row[c_idx] for row in normalized)
    ]
    if not keep_cols:
        return []
    return [[row[c_idx] for c_idx in keep_cols] for row in normalized]


def rows_to_markdown(rows: Sequence[Sequence[str]]) -> str:
    """Render normalized table rows as a standard GitHub-flavored Markdown table."""
    if not rows:
        return ""
    ncols = max(len(r) for r in rows)
    if ncols == 0:
        return ""

    padded = [list(r) + [""] * (ncols - len(r)) for r in rows]
    header = padded[0]
    # Give blank leading header cell a clear label if data rows have row labels.
    if not header[0] and len(padded) > 1 and any(r[0] for r in padded[1:]):
        header = ["项目", *header[1:]]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * ncols) + " |",
    ]
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _bbox_inside(inner: BBox, outer: BBox, tolerance: float = 2.0) -> bool:
    return (
        inner[0] >= outer[0] - tolerance
        and inner[1] >= outer[1] - tolerance
        and inner[2] <= outer[2] + tolerance
        and inner[3] <= outer[3] + tolerance
    )


def _bbox_center_in(inner: BBox, outer: BBox, tolerance: float = 1.5) -> bool:
    cx = (inner[0] + inner[2]) / 2.0
    cy = (inner[1] + inner[3]) / 2.0
    return (
        outer[0] - tolerance <= cx <= outer[2] + tolerance
        and outer[1] - tolerance <= cy <= outer[3] + tolerance
    )


def _is_header_or_footer_text(text: str, bbox: BBox, page_height: float) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    y0, y1 = bbox[1], bbox[3]
    in_top_margin = y1 <= page_height * 0.09
    in_bottom_margin = y0 >= page_height * 0.92

    if in_top_margin or in_bottom_margin:
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        if all(_PURE_PAGE_NUM_RE.match(ln) or _RUNNING_HEADER_RE.search(ln) for ln in lines):
            return True
    return False


class SectionTracker:
    """Tracks current Level-1 section and Level-2 subsection across PDF pages."""

    def __init__(self, toc: Sequence[Sequence] | None = None) -> None:
        self._toc_by_page: dict[int, list[tuple[int, str]]] = {}
        if toc:
            for entry in toc:
                if len(entry) >= 3:
                    level, title, page_num = int(entry[0]), str(entry[1]).strip(), int(entry[2])
                    if title and page_num >= 1:
                        self._toc_by_page.setdefault(page_num, []).append((level, title))
        self.section: str = "封面与前言"
        self.subsection: str = ""

    def on_page_start(self, page_num: int) -> None:
        entries = self._toc_by_page.get(page_num, [])
        for level, title in entries:
            if level == 1:
                self.section = title
                self.subsection = ""
            elif level == 2 and not self.subsection:
                self.subsection = title

    def update_from_text(self, text: str) -> None:
        for line in text.splitlines():
            cleaned = line.strip()
            if not cleaned or len(cleaned) > 60:
                continue
            if _SECTION_L1_RE.match(cleaned):
                self.section = cleaned
                self.subsection = ""
            elif _SECTION_L2_RE.match(cleaned):
                self.subsection = cleaned


def _extract_page_tables(plumber_page) -> list[tuple[BBox, list[list[str | None]], list[list[str]]]]:
    """Extract valid, non-nested tables from a pdfplumber page."""
    # Fast skip for text-only pages that have no ruled lines/rects.
    if len(plumber_page.edges) < 4:
        return []

    found = plumber_page.find_tables()
    if not found:
        return []

    candidates: list[tuple[BBox, list[list[str | None]], list[list[str]]]] = []
    for tb in found:
        bbox = tuple(float(v) for v in tb.bbox)
        raw_rows = tb.extract() or []
        norm_rows = normalize_table_rows(raw_rows)
        # Filter out degenerate 1-row artifacts (e.g. chart badges like ['100', '.00', '%']).
        if len(norm_rows) < 2:
            continue
        non_empty_cells = sum(1 for r in norm_rows for c in r if c)
        if non_empty_cells < 2:
            continue
        candidates.append((bbox, raw_rows, norm_rows))

    # Drop nested artifact tables fully enclosed inside a larger table.
    filtered: list[tuple[BBox, list[list[str | None]], list[list[str]]]] = []
    for idx, (bbox, raw_rows, norm_rows) in enumerate(candidates):
        nested = False
        for j, (other_bbox, _, _) in enumerate(candidates):
            if idx != j and _bbox_inside(bbox, other_bbox) and bbox != other_bbox:
                nested = True
                break
        if not nested:
            filtered.append((bbox, raw_rows, norm_rows))

    filtered.sort(key=lambda item: (item[0][1], item[0][0]))
    return filtered


def _clean_body_block_text(raw_text: str) -> str:
    lines = [ln.strip() for ln in raw_text.replace("\r\n", "\n").splitlines()]
    lines = [ln for ln in lines if ln and not _PURE_PAGE_NUM_RE.match(ln)]
    if not lines:
        return ""
    # Preserve standalone heading/unit lines while joining wrapped prose lines cleanly.
    merged_lines: list[str] = []
    buf: list[str] = []

    def _flush() -> None:
        if buf:
            merged_lines.append(_join_wrapped_lines("\n".join(buf)))
            buf.clear()

    for ln in lines:
        if (
            _SECTION_L1_RE.match(ln)
            or _SECTION_L2_RE.match(ln)
            or _UNIT_LINE_RE.search(ln)
            or len(ln) <= 28
            and (ln.endswith("：") or ln.endswith(":"))
        ):
            _flush()
            merged_lines.append(ln)
        else:
            buf.append(ln)
            if ln.endswith(("。", "；", "！", "？", "：")):
                _flush()
    _flush()
    return "\n".join(merged_lines).strip()


def merge_elements_to_blocks(elements: Sequence[PageElement]) -> list[ParsedBlock]:
    """Stitch cross-page continuation tables and attach preceding heading/unit context."""
    blocks: list[ParsedBlock] = []

    for elem in elements:
        if elem.kind == "text":
            if not elem.text.strip():
                continue
            blocks.append(
                ParsedBlock(
                    kind="text",
                    section=elem.section,
                    subsection=elem.subsection,
                    page_start=elem.page_num,
                    page_end=elem.page_num,
                    text=elem.text.strip(),
                )
            )
            continue

        # Table element: check if it is a direct cross-page continuation of the previous block.
        if (
            blocks
            and blocks[-1].kind == "table"
            and blocks[-1].section == elem.section
            and elem.page_num == blocks[-1].page_end + 1
            and elem.rows
            and blocks[-1].table_rows
            and len(elem.rows[0]) == len(blocks[-1].table_rows[0])
        ):
            prev_table = blocks[-1]
            # Deduplicate repeated header row on continuation page.
            rows_to_add = elem.rows[1:] if elem.rows[0] == prev_table.table_rows[0] else elem.rows
            prev_table.table_rows.extend(rows_to_add)
            prev_table.page_end = elem.page_num
            prev_table.text = rows_to_markdown(prev_table.table_rows)
            continue

        blocks.append(
            ParsedBlock(
                kind="table",
                section=elem.section,
                subsection=elem.subsection,
                page_start=elem.page_num,
                page_end=elem.page_num,
                text=rows_to_markdown(elem.rows),
                table_rows=[list(r) for r in elem.rows],
            )
        )

    # Attach preceding short title / monetary unit lines (e.g. '单位：元') to table blocks.
    for idx, blk in enumerate(blocks):
        if blk.kind != "table":
            continue
        context_lines: list[str] = []
        # Look back up to 2 immediately preceding text blocks on the same/previous page in same section.
        lookback = idx - 1
        collected = 0
        while lookback >= 0 and collected < 2:
            prev = blocks[lookback]
            if prev.kind != "text" or prev.section != blk.section or prev.page_end < blk.page_start - 1:
                break
            tail_lines = [ln.strip() for ln in prev.text.splitlines() if ln.strip()][-2:]
            for ln in reversed(tail_lines):
                if len(ln) <= 80 and (
                    _UNIT_LINE_RE.search(ln)
                    or _SECTION_L2_RE.match(ln)
                    or ln.startswith(("1、", "2、", "3、", "4、", "（1）", "（2）", "表"))
                    or ln.endswith(("表", "情况", "数据", "指标", "构成", "明细", "：", ":"))
                ):
                    context_lines.insert(0, ln)
                    collected += 1
                    if collected >= 2:
                        break
            lookback -= 1

        if not context_lines and blk.subsection:
            context_lines.append(blk.subsection)
        blk.context_prefix = "\n".join(context_lines)

    return blocks


def parse_pdf_to_blocks(
    pdf_path: Path | str,
    *,
    max_pages: int | None = None,
) -> list[ParsedBlock]:
    """Parse a financial report PDF into ordered text & restored Markdown table blocks."""
    path = Path(pdf_path)
    elements: list[PageElement] = []

    with pymupdf.open(path) as mupdf_doc, pdfplumber.open(path) as plumber_doc:
        tracker = SectionTracker(mupdf_doc.get_toc())
        total_pages = min(mupdf_doc.page_count, max_pages) if max_pages else mupdf_doc.page_count

        for page_idx in range(total_pages):
            page_num = page_idx + 1
            tracker.on_page_start(page_num)

            mupdf_page = mupdf_doc[page_idx]
            plumber_page = plumber_doc.pages[page_idx]
            page_height = float(mupdf_page.rect.height)

            tables = _extract_page_tables(plumber_page)
            table_bboxes = [tb[0] for tb in tables]

            page_elems: list[PageElement] = []

            # Extract body text blocks outside detected table bboxes.
            for block in mupdf_page.get_text("blocks"):
                # PyMuPDF block tuple: (x0, y0, x1, y1, text, block_no, block_type)
                if len(block) < 7 or block[6] != 0:
                    continue
                bbox: BBox = (float(block[0]), float(block[1]), float(block[2]), float(block[3]))
                raw_text = str(block[4])
                if _is_header_or_footer_text(raw_text, bbox, page_height):
                    continue
                if any(_bbox_center_in(bbox, tb_bbox) for tb_bbox in table_bboxes):
                    continue
                cleaned_text = _clean_body_block_text(raw_text)
                if not cleaned_text:
                    continue
                page_elems.append(
                    PageElement(
                        kind="text",
                        page_num=page_num,
                        bbox=bbox,
                        text=cleaned_text,
                    )
                )

            for tb_bbox, raw_rows, norm_rows in tables:
                page_elems.append(
                    PageElement(
                        kind="table",
                        page_num=page_num,
                        bbox=tb_bbox,
                        raw_rows=raw_rows,
                        rows=norm_rows,
                    )
                )

            # Sort page elements in natural top-to-bottom reading order and assign sections.
            page_elems.sort(key=lambda e: (e.bbox[1], e.bbox[0]))
            for elem in page_elems:
                if elem.kind == "text":
                    tracker.update_from_text(elem.text)
                elem.section = tracker.section
                elem.subsection = tracker.subsection
                elements.append(elem)

    return merge_elements_to_blocks(elements)
