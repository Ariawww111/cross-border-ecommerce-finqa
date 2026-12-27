"""Local hybrid storage: SQLite chunk metadata + L2-normalized NumPy vector matrix."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from typing import Iterator, Sequence

import numpy as np

from finqa.index.embedder import l2_normalize
from finqa.models import BusinessModel, ChunkType, DocumentChunk, ReportType


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS chunks (
    row_idx INTEGER PRIMARY KEY,
    chunk_id TEXT NOT NULL UNIQUE,
    company TEXT NOT NULL,
    stock_code TEXT NOT NULL,
    business_model TEXT NOT NULL,
    report_type TEXT NOT NULL,
    report_year INTEGER NOT NULL,
    report_period TEXT NOT NULL,
    report_title TEXT NOT NULL,
    section TEXT NOT NULL,
    subsection TEXT NOT NULL,
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    chunk_type TEXT NOT NULL,
    content TEXT NOT NULL,
    char_count INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_company_rtype ON chunks(company, report_type);
CREATE INDEX IF NOT EXISTS idx_chunks_model_rtype ON chunks(business_model, report_type);
CREATE INDEX IF NOT EXISTS idx_chunks_stock_rtype ON chunks(stock_code, report_type);
"""


def _row_to_chunk(row: tuple) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=row[1],
        company=row[2],
        stock_code=row[3],
        business_model=BusinessModel(row[4]),
        report_type=ReportType(row[5]),
        report_year=int(row[6]),
        report_period=row[7],
        report_title=row[8],
        section=row[9],
        subsection=row[10],
        page_start=int(row[11]),
        page_end=int(row[12]),
        chunk_type=ChunkType(row[13]),
        content=row[14],
        char_count=int(row[15]),
    )


class IndexStore:
    """Manages persistent SQLite metadata, NumPy dense vectors, and index metadata."""

    def __init__(self, index_dir: Path | str) -> None:
        self.index_dir = Path(index_dir)
        self.db_path = self.index_dir / "chunks.db"
        self.embeddings_path = self.index_dir / "embeddings.npy"
        self.meta_path = self.index_dir / "meta.json"
        self._embeddings: np.ndarray | None = None
        self._meta: dict = {}

    def exists(self) -> bool:
        return self.db_path.is_file() and self.embeddings_path.is_file()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def save(
        self,
        chunks: Sequence[DocumentChunk],
        embeddings: np.ndarray,
        meta: dict | None = None,
    ) -> None:
        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                f"Chunk count ({len(chunks)}) != embedding rows ({embeddings.shape[0]})"
            )
        self.index_dir.mkdir(parents=True, exist_ok=True)
        normalized = l2_normalize(embeddings)

        with closing(self._connect()) as conn:
            with conn:
                conn.execute("DROP TABLE IF EXISTS chunks")
                conn.executescript(_SCHEMA_SQL)
                rows = [
                    (
                        idx,
                        c.chunk_id,
                        c.company,
                        c.stock_code,
                        c.business_model.value,
                        c.report_type.value,
                        c.report_year,
                        c.report_period,
                        c.report_title,
                        c.section,
                        c.subsection,
                        c.page_start,
                        c.page_end,
                        c.chunk_type.value,
                        c.content,
                        c.char_count if c.char_count is not None else len(c.content),
                    )
                    for idx, c in enumerate(chunks)
                ]
                conn.executemany(
                    """
                    INSERT INTO chunks VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    rows,
                )

        np.save(self.embeddings_path, normalized)
        self._embeddings = normalized

        meta_payload = dict(meta or {})
        meta_payload.update(
            {
                "total_chunks": len(chunks),
                "dimensions": int(normalized.shape[1]) if normalized.ndim == 2 and normalized.size else 0,
            }
        )
        self.meta_path.write_text(
            json.dumps(meta_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._meta = meta_payload

    def load(self) -> None:
        if not self.exists():
            raise FileNotFoundError(f"Index artifacts missing in {self.index_dir}")
        self._embeddings = np.load(self.embeddings_path).astype(np.float32, copy=False)
        if self.meta_path.is_file():
            self._meta = json.loads(self.meta_path.read_text(encoding="utf-8"))

    @property
    def meta(self) -> dict:
        if not self._meta and self.meta_path.is_file():
            self._meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        return self._meta

    @property
    def embeddings(self) -> np.ndarray:
        if self._embeddings is None:
            self.load()
        assert self._embeddings is not None
        return self._embeddings

    @property
    def total_chunks(self) -> int:
        return int(self.embeddings.shape[0])

    @property
    def dimensions(self) -> int:
        return int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 else 0

    def filter_row_indices(
        self,
        *,
        companies: Sequence[str] | None = None,
        business_models: Sequence[BusinessModel | str] | None = None,
        report_type: ReportType | str | None = None,
    ) -> np.ndarray:
        clauses: list[str] = []
        params: list[str] = []

        if companies:
            placeholders = ",".join("?" for _ in companies)
            clauses.append(f"company IN ({placeholders})")
            params.extend(companies)
        if business_models:
            model_vals = [m.value if isinstance(m, BusinessModel) else str(m) for m in business_models]
            placeholders = ",".join("?" for _ in model_vals)
            clauses.append(f"business_model IN ({placeholders})")
            params.extend(model_vals)
        if report_type and str(report_type) != "all":
            rt_val = report_type.value if isinstance(report_type, ReportType) else str(report_type)
            clauses.append("report_type = ?")
            params.append(rt_val)

        sql = "SELECT row_idx FROM chunks"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY row_idx ASC"

        with closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return np.asarray([int(r[0]) for r in rows], dtype=np.int64)

    def get_chunks_by_indices(self, row_indices: Sequence[int]) -> dict[int, DocumentChunk]:
        if not row_indices:
            return {}
        unique_ids = sorted({int(i) for i in row_indices})
        placeholders = ",".join("?" for _ in unique_ids)
        sql = f"SELECT * FROM chunks WHERE row_idx IN ({placeholders})"
        with closing(self._connect()) as conn:
            rows = conn.execute(sql, unique_ids).fetchall()
        return {int(r[0]): _row_to_chunk(r) for r in rows}

    def get_sections_by_indices(self, row_indices: Sequence[int]) -> dict[int, str]:
        if not row_indices:
            return {}
        unique_ids = sorted({int(i) for i in row_indices})
        placeholders = ",".join("?" for _ in unique_ids)
        sql = f"SELECT row_idx, section FROM chunks WHERE row_idx IN ({placeholders})"
        with closing(self._connect()) as conn:
            rows = conn.execute(sql, unique_ids).fetchall()
        return {int(r[0]): str(r[1]) for r in rows}

    def get_chunk_by_id(self, chunk_id: str) -> tuple[int, DocumentChunk] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
        if not row:
            return None
        return int(row[0]), _row_to_chunk(row)

    def get_adjacent_chunk_ids(self, row_idx: int, company: str, report_type: str) -> tuple[str | None, str | None]:
        with closing(self._connect()) as conn:
            prev_row = conn.execute(
                "SELECT chunk_id FROM chunks WHERE row_idx = ? AND company = ? AND report_type = ?",
                (row_idx - 1, company, report_type),
            ).fetchone()
            next_row = conn.execute(
                "SELECT chunk_id FROM chunks WHERE row_idx = ? AND company = ? AND report_type = ?",
                (row_idx + 1, company, report_type),
            ).fetchone()
        return (prev_row[0] if prev_row else None, next_row[0] if next_row else None)

    def vector_search(
        self,
        query_vec: np.ndarray,
        *,
        candidate_indices: np.ndarray | None = None,
        top_k: int = 30,
    ) -> list[tuple[int, float]]:
        """Return [(row_idx, cosine_similarity)] sorted descending."""
        matrix = self.embeddings
        if matrix.shape[0] == 0:
            return []

        q = l2_normalize(query_vec)
        if candidate_indices is not None:
            if len(candidate_indices) == 0:
                return []
            sub = matrix[candidate_indices]
            scores = sub @ q
            k = min(top_k, len(scores))
            top_local = np.argpartition(scores, -k)[-k:]
            top_local = top_local[np.argsort(scores[top_local])[::-1]]
            return [(int(candidate_indices[i]), float(scores[i])) for i in top_local]

        scores = matrix @ q
        k = min(top_k, len(scores))
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [(int(i), float(scores[i])) for i in top_idx]

    def get_company_report_stats(self) -> list[dict]:
        """Aggregate indexed companies, business models, and report chunk counts."""
        sql = """
        SELECT company, stock_code, business_model, report_type, report_year, report_period,
               COUNT(*) as chunk_count,
               SUM(CASE WHEN chunk_type = 'table' THEN 1 ELSE 0 END) as table_count,
               MAX(page_end) as max_page
        FROM chunks
        GROUP BY company, stock_code, business_model, report_type, report_year, report_period
        ORDER BY stock_code ASC, report_type ASC
        """
        with closing(self._connect()) as conn:
            rows = conn.execute(sql).fetchall()

        grouped: dict[str, dict] = {}
        for r in rows:
            company, code, model, rtype, ryear, rperiod, cnt, tcnt, max_page = r
            entry = grouped.setdefault(
                company,
                {
                    "company": company,
                    "stock_code": code,
                    "business_model": model,
                    "reports": [],
                },
            )
            entry["reports"].append(
                {
                    "report_type": rtype,
                    "report_year": int(ryear),
                    "report_period": rperiod,
                    "chunk_count": int(cnt),
                    "table_chunk_count": int(tcnt),
                    "page_count": int(max_page),
                }
            )
        return list(grouped.values())
