"""Embedding clients: DashScope async batch (text-embedding-async-v2) & OpenAI-compatible sync."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import re
import time
from typing import Callable, Protocol, Sequence
from urllib.parse import urlparse

import httpx
import numpy as np

from finqa.config import AppSettings


class EmbeddingClient(Protocol):
    """Unified interface for document batch embedding and online query embedding."""

    @property
    def document_model(self) -> str: ...

    @property
    def query_model(self) -> str: ...

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        on_progress: Callable[[str], None] | None = None,
        on_batch_done: Callable[[int, np.ndarray], None] | None = None,
    ) -> tuple[np.ndarray, int]:
        """Return (L2-normalized float32 embeddings of shape (N, D), total_tokens)."""
        ...

    def embed_query(self, text: str) -> tuple[np.ndarray, int]:
        """Return (L2-normalized float32 vector of shape (D,), total_tokens)."""
        ...


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D float32 numpy array safely."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32)


_PUA_AND_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ue000-\uf8ff]")


def sanitize_single_line_text(text: str, *, max_chars: int = 1500) -> str:
    """Normalize a chunk into a non-empty single line safe for async batch text files."""
    cleaned = _PUA_AND_CTRL_RE.sub("", text)
    single = re.sub(r"[\r\n\t]+", " ", cleaned)
    single = re.sub(r" {2,}", " ", single).strip()
    if not single:
        single = "空内容"
    if len(single) > max_chars:
        single = single[:max_chars]
    return single


def _extract_bucket_from_upload_host(upload_host: str) -> str:
    host = urlparse(upload_host).hostname or ""
    if "." in host:
        return host.split(".", 1)[0]
    return ""


def parse_dashscope_async_result_partial(
    raw_bytes: bytes,
    expected_count: int,
) -> tuple[dict[int, np.ndarray], list[int], int]:
    """Decompress (if gzipped) and parse DashScope async JSONL, keeping successes and listing failed indices."""
    if raw_bytes[:2] == b"\x1f\x8b":
        text = gzip.decompress(raw_bytes).decode("utf-8")
    else:
        text = raw_bytes.decode("utf-8")

    vectors_by_index: dict[int, np.ndarray] = {}
    total_tokens = 0

    for line_no, raw_line in enumerate(text.splitlines()):
        stripped = raw_line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)

        if "usage" in obj and isinstance(obj["usage"], dict):
            total_tokens += int(obj["usage"].get("total_tokens", 0) or 0)

        # Format A: {"output": {"text_index": 0, "embedding": [...], "code": 200, "message": "Success", "usage": ...}}
        output = obj.get("output")
        if isinstance(output, dict) and "embedding" in output:
            idx = int(output.get("text_index", line_no))
            if isinstance(output.get("usage"), dict):
                total_tokens += int(output["usage"].get("total_tokens", 0) or 0)
            emb = output.get("embedding")
            if emb:
                vectors_by_index[idx] = l2_normalize(np.asarray(emb, dtype=np.float32))
            continue

        # Format B: {"output": {"embeddings": [{"text_index": 0, "embedding": [...]}]}}
        if isinstance(output, dict) and isinstance(output.get("embeddings"), list):
            for item in output["embeddings"]:
                idx = int(item.get("text_index", line_no))
                emb = item.get("embedding")
                if emb:
                    vectors_by_index[idx] = l2_normalize(np.asarray(emb, dtype=np.float32))
            continue

        # Format C: {"text_index": 0, "embedding": [...], "code": "", "message": ""}
        if "embedding" in obj and "text_index" in obj:
            idx = int(obj["text_index"])
            emb = obj.get("embedding")
            if emb:
                vectors_by_index[idx] = l2_normalize(np.asarray(emb, dtype=np.float32))
            continue

        # Format D: {"index": 0, "embedding": [...]}
        if "embedding" in obj and obj["embedding"]:
            idx = int(obj.get("index", line_no))
            vectors_by_index[idx] = l2_normalize(np.asarray(obj["embedding"], dtype=np.float32))

    missing_indices = [i for i in range(expected_count) if i not in vectors_by_index]
    return vectors_by_index, missing_indices, total_tokens


def parse_dashscope_async_result_bytes(
    raw_bytes: bytes,
    expected_count: int,
) -> tuple[np.ndarray, int]:
    """Strict wrapper requiring all expected_count embeddings to be present."""
    vectors_by_index, missing_indices, total_tokens = parse_dashscope_async_result_partial(
        raw_bytes, expected_count
    )
    if missing_indices:
        raise RuntimeError(
            f"Async embedding count mismatch: got {len(vectors_by_index)}, "
            f"expected {expected_count} (first missing indices: {missing_indices[:10]})"
        )
    ordered = [vectors_by_index[i] for i in range(expected_count)]
    return np.vstack(ordered).astype(np.float32), total_tokens


class DashScopeAsyncEmbedder:
    """DashScope async batch embedder (text-embedding-async-v2) + sync query embedder (text-embedding-v2)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "text-embedding-async-v2",
        query_model: str = "text-embedding-v2",
        compatible_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        native_api_base: str = "https://dashscope.aliyuncs.com/api/v1",
        max_lines_per_job: int = 2000,
        max_chars_per_line: int = 1500,
        sync_fallback_batch_size: int = 25,
        async_retry_threshold: int = 200,
        poll_interval_s: float = 3.0,
        per_task_timeout_s: float = 240.0,
        poll_timeout_s: float = 1800.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._query_model = query_model
        self._compatible_base_url = compatible_base_url.rstrip("/")
        self._native_api_base = native_api_base.rstrip("/")
        self.max_lines_per_job = max_lines_per_job
        self.max_chars_per_line = max_chars_per_line
        self.sync_fallback_batch_size = max(1, min(sync_fallback_batch_size, 25))
        self.async_retry_threshold = async_retry_threshold
        self.poll_interval_s = poll_interval_s
        self.per_task_timeout_s = per_task_timeout_s
        self.poll_timeout_s = poll_timeout_s
        self._owns_client = http_client is None
        self.client = http_client or httpx.Client(timeout=120.0, follow_redirects=True)

    @property
    def document_model(self) -> str:
        return self._model

    @property
    def query_model(self) -> str:
        return self._query_model

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    def _upload_lines_to_temp_oss(self, lines: Sequence[str], filename: str) -> str:
        """Upload UTF-8 one-text-per-line file via DashScope temporary OSS policy."""
        policy_url = f"{self._native_api_base}/uploads"
        policy_resp = self.client.get(
            policy_url,
            headers=self._auth_headers(),
            params={"action": "getPolicy", "model": self._model},
        )
        policy_resp.raise_for_status()
        policy_body = policy_resp.json()
        policy_data = policy_body.get("data") or {}
        if not policy_data or "upload_host" not in policy_data:
            raise RuntimeError(f"Unexpected DashScope upload policy response: {policy_body}")

        upload_host = str(policy_data["upload_host"])
        upload_dir = str(policy_data["upload_dir"]).strip("/")
        file_key = f"{upload_dir}/{filename}" if upload_dir else filename

        form_data: dict[str, str] = {
            "OSSAccessKeyId": str(policy_data["oss_access_key_id"]),
            "Signature": str(policy_data["signature"]),
            "policy": str(policy_data["policy"]),
            "key": file_key,
            "success_action_status": "200",
        }
        if "x_oss_object_acl" in policy_data:
            form_data["x-oss-object-acl"] = str(policy_data["x_oss_object_acl"])
        if "x_oss_forbid_overwrite" in policy_data:
            form_data["x-oss-forbid-overwrite"] = str(policy_data["x_oss_forbid_overwrite"])

        payload_bytes = ("\n".join(lines) + "\n").encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                upload_resp = self.client.post(
                    upload_host,
                    data=form_data,
                    files={"file": (filename, payload_bytes, "text/plain; charset=utf-8")},
                )
                if upload_resp.status_code in (200, 201, 204):
                    return f"oss://{file_key}"
                last_err = RuntimeError(
                    f"DashScope temp OSS upload failed ({upload_resp.status_code}): {upload_resp.text[:300]}"
                )
            except Exception as exc:
                last_err = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))

        raise RuntimeError(f"DashScope temp OSS upload failed after 3 attempts: {last_err}")

    def _submit_async_task(self, oss_url: str, *, text_type: str = "document") -> str:
        endpoint = f"{self._native_api_base}/services/embeddings/text-embedding/text-embedding"
        headers = {
            **self._auth_headers(),
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable",
            "X-DashScope-OssResourceResolve": "enable",
        }
        payload = {
            "model": self._model,
            "input": {"url": oss_url},
            "parameters": {"text_type": text_type},
        }
        resp = self.client.post(endpoint, headers=headers, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(
                f"DashScope async embedding submit failed ({resp.status_code}): {resp.text[:400]}"
            )
        body = resp.json()
        task_id = (body.get("output") or {}).get("task_id")
        if not task_id:
            raise RuntimeError(f"Missing task_id in DashScope async response: {body}")
        return str(task_id)

    def _poll_task(self, task_id: str, *, on_progress: Callable[[str], None] | None = None) -> tuple[str, int]:
        status_url = f"{self._native_api_base}/tasks/{task_id}"
        deadline = time.monotonic() + self.poll_timeout_s
        last_status = ""

        while True:
            resp = self.client.get(status_url, headers=self._auth_headers())
            resp.raise_for_status()
            body = resp.json()
            output = body.get("output") or {}
            status = str(output.get("task_status") or "").upper()
            if status != last_status and on_progress:
                on_progress(f"task {task_id}: {status}")
                last_status = status

            if status == "SUCCEEDED":
                result_url = str(output.get("url") or "")
                if not result_url:
                    raise RuntimeError(f"Task {task_id} succeeded without output.url: {body}")
                usage_tokens = int((body.get("usage") or {}).get("total_tokens", 0) or 0)
                return result_url, usage_tokens

            if status in ("FAILED", "CANCELED", "UNKNOWN"):
                raise RuntimeError(f"DashScope async task {task_id} ended with {status}: {body}")

            if time.monotonic() >= deadline:
                raise TimeoutError(f"DashScope async task {task_id} timed out after {self.poll_timeout_s}s")
            time.sleep(self.poll_interval_s)

    def _embed_sync_texts(
        self,
        texts: Sequence[str],
        *,
        text_type: str = "document",
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[np.ndarray, int]:
        """Embed texts synchronously via same-space text-embedding-v2 (used for query & failed async lines)."""
        native_url = f"{self._native_api_base}/services/embeddings/text-embedding/text-embedding"
        headers = {**self._auth_headers(), "Content-Type": "application/json"}
        parts: list[np.ndarray] = []
        total_tokens = 0

        for start in range(0, len(texts), self.sync_fallback_batch_size):
            batch = list(texts[start : start + self.sync_fallback_batch_size])
            payload = {
                "model": self._query_model,
                "input": {"texts": batch},
                "parameters": {"text_type": text_type},
            }
            last_err: Exception | None = None
            for attempt in range(4):
                try:
                    resp = self.client.post(native_url, headers=headers, json=payload)
                    if resp.status_code == 200:
                        body = resp.json()
                        embs = (body.get("output") or {}).get("embeddings") or []
                        if len(embs) == len(batch):
                            embs_sorted = sorted(embs, key=lambda x: int(x.get("text_index", 0)))
                            vecs = l2_normalize(
                                np.asarray([e["embedding"] for e in embs_sorted], dtype=np.float32)
                            )
                            parts.append(vecs)
                            total_tokens += int((body.get("usage") or {}).get("total_tokens", 0) or 0)
                            last_err = None
                            break
                    # Fallback to OpenAI-compatible endpoint if native call didn't return 200.
                    compat_url = f"{self._compatible_base_url}/embeddings"
                    compat_resp = self.client.post(
                        compat_url,
                        headers=headers,
                        json={"model": self._query_model, "input": batch, "encoding_format": "float"},
                    )
                    if compat_resp.status_code != 200:
                        detail = compat_resp.text[:300]
                        if "Arrearage" in detail or "overdue-payment" in detail:
                            raise RuntimeError(
                                "阿里云百炼账号余额不足/欠费 (Arrearage)，请先在百炼控制台充值后重试。"
                            )
                        compat_resp.raise_for_status()
                    compat_body = compat_resp.json()
                    items = sorted(compat_body["data"], key=lambda x: int(x["index"]))
                    vecs = l2_normalize(
                        np.asarray([it["embedding"] for it in items], dtype=np.float32)
                    )
                    parts.append(vecs)
                    total_tokens += int((compat_body.get("usage") or {}).get("total_tokens", 0) or 0)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    if "Arrearage" in str(exc) or "余额不足" in str(exc):
                        break
                    if attempt < 3:
                        time.sleep(1.0 * (attempt + 1))
            if last_err is not None:
                raise RuntimeError(f"Sync fallback embedding failed at offset {start}: {last_err}")

            if on_progress and (start == 0 or (start // self.sync_fallback_batch_size) % 20 == 0):
                on_progress(
                    f"Sync fallback ({self._query_model}): {min(start + len(batch), len(texts))}/{len(texts)}"
                )

        return np.vstack(parts).astype(np.float32), total_tokens

    def _process_completed_batch(
        self,
        batch_idx: int,
        start: int,
        batch: list[str],
        result_url: str,
        task_tokens: int,
        *,
        on_progress: Callable[[str], None] | None = None,
        on_batch_done: Callable[[int, np.ndarray], None] | None = None,
    ) -> tuple[np.ndarray, int]:
        res_resp = self.client.get(result_url)
        res_resp.raise_for_status()
        vecs_map, missing_indices, file_tokens = parse_dashscope_async_result_partial(
            res_resp.content, len(batch)
        )
        batch_tokens = max(task_tokens, file_tokens)

        if len(missing_indices) > self.async_retry_threshold:
            if on_progress:
                on_progress(
                    f"Batch {batch_idx + 1}: {len(vecs_map)}/{len(batch)} succeeded; "
                    f"retrying {len(missing_indices)} failed items via async pass..."
                )
            retry_batch = [batch[i] for i in missing_indices]
            retry_oss = self._upload_lines_to_temp_oss(
                retry_batch, f"finqa_retry_{int(time.time())}_{batch_idx}.txt"
            )
            retry_task_id = self._submit_async_task(retry_oss, text_type="document")
            retry_url, retry_task_tokens = self._poll_task(retry_task_id, on_progress=on_progress)
            retry_resp = self.client.get(retry_url)
            retry_resp.raise_for_status()
            retry_map, retry_still_missing, retry_file_tokens = parse_dashscope_async_result_partial(
                retry_resp.content, len(retry_batch)
            )
            batch_tokens += max(retry_task_tokens, retry_file_tokens)
            for local_i, vec in retry_map.items():
                vecs_map[missing_indices[local_i]] = vec
            missing_indices = [missing_indices[local_i] for local_i in retry_still_missing]

        if missing_indices:
            if on_progress:
                on_progress(
                    f"Batch {batch_idx + 1}: {len(vecs_map)}/{len(batch)} succeeded via async; "
                    f"recovering {len(missing_indices)} remaining items via {self._query_model}..."
                )
            retry_texts = [batch[i] for i in missing_indices]
            fallback_vecs, fallback_tokens = self._embed_sync_texts(
                retry_texts, text_type="document", on_progress=on_progress
            )
            batch_tokens += fallback_tokens
            for pos, orig_i in enumerate(missing_indices):
                vecs_map[orig_i] = fallback_vecs[pos]

        ordered = [vecs_map[i] for i in range(len(batch))]
        batch_mat = np.vstack(ordered).astype(np.float32)
        if on_batch_done is not None:
            on_batch_done(start, batch_mat)
        return batch_mat, batch_tokens

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        on_progress: Callable[[str], None] | None = None,
        on_batch_done: Callable[[int, np.ndarray], None] | None = None,
        existing_task_ids: dict[int, str] | None = None,
    ) -> tuple[np.ndarray, int]:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32), 0

        sanitized = [sanitize_single_line_text(t, max_chars=self.max_chars_per_line) for t in texts]
        total_batches = (len(sanitized) + self.max_lines_per_job - 1) // self.max_lines_per_job
        batches: list[tuple[int, list[str]]] = [
            (
                batch_idx * self.max_lines_per_job,
                sanitized[batch_idx * self.max_lines_per_job : (batch_idx + 1) * self.max_lines_per_job],
            )
            for batch_idx in range(total_batches)
        ]

        # Step 1: Submit all batches up front (reusing any in-flight task IDs) so DashScope runs them in parallel.
        pending: dict[int, str] = {}
        oss_urls: dict[int, str] = {}
        started_at: dict[int, float] = {}
        resubmitted: set[int] = set()
        reused = existing_task_ids or {}

        for batch_idx, (_, batch) in enumerate(batches):
            if batch_idx in reused:
                pending[batch_idx] = reused[batch_idx]
                started_at[batch_idx] = time.monotonic()
                if on_progress:
                    on_progress(f"Reusing in-flight batch {batch_idx + 1}/{total_batches}, task_id={pending[batch_idx]}")
                continue
            filename = f"finqa_batch_{int(time.time())}_{batch_idx}.txt"
            if on_progress:
                on_progress(
                    f"Uploading batch {batch_idx + 1}/{total_batches} ({len(batch)} lines) to DashScope temp OSS..."
                )
            oss_url = self._upload_lines_to_temp_oss(batch, filename)
            oss_urls[batch_idx] = oss_url
            tid = self._submit_async_task(oss_url, text_type="document")
            pending[batch_idx] = tid
            started_at[batch_idx] = time.monotonic()
            if on_progress:
                on_progress(f"Submitted batch {batch_idx + 1}/{total_batches}, task_id={tid}")

        # Step 2: Stream-poll all tasks; download & cache each batch immediately upon completion,
        # and auto-resubmit once if a task stalls beyond per_task_timeout_s.
        batch_results: dict[int, np.ndarray] = {}
        last_status: dict[int, str] = {}
        total_tokens = 0
        deadline = time.monotonic() + self.poll_timeout_s

        while pending:
            for batch_idx in list(pending.keys()):
                tid = pending[batch_idx]
                status_url = f"{self._native_api_base}/tasks/{tid}"
                resp = self.client.get(status_url, headers=self._auth_headers())
                resp.raise_for_status()
                body = resp.json()
                output = body.get("output") or {}
                status = str(output.get("task_status") or "").upper()
                if status != last_status.get(batch_idx) and on_progress:
                    on_progress(f"batch {batch_idx + 1} task {tid}: {status}")
                    last_status[batch_idx] = status

                if status == "SUCCEEDED":
                    result_url = str(output.get("url") or "")
                    if not result_url:
                        raise RuntimeError(f"Task {tid} succeeded without output.url: {body}")
                    usage_tokens = int((body.get("usage") or {}).get("total_tokens", 0) or 0)
                    start, batch = batches[batch_idx]
                    batch_mat, b_tokens = self._process_completed_batch(
                        batch_idx,
                        start,
                        batch,
                        result_url,
                        usage_tokens,
                        on_progress=on_progress,
                        on_batch_done=on_batch_done,
                    )
                    batch_results[batch_idx] = batch_mat
                    total_tokens += b_tokens
                    del pending[batch_idx]
                elif status in ("FAILED", "CANCELED", "UNKNOWN"):
                    raise RuntimeError(f"DashScope async task {tid} ended with {status}: {body}")
                elif (time.monotonic() - started_at[batch_idx]) > self.per_task_timeout_s:
                    start, batch = batches[batch_idx]
                    if batch_idx not in resubmitted:
                        resubmitted.add(batch_idx)
                        oss_url = oss_urls.get(batch_idx) or self._upload_lines_to_temp_oss(
                            batch, f"finqa_resubmit_{int(time.time())}_{batch_idx}.txt"
                        )
                        new_tid = self._submit_async_task(oss_url, text_type="document")
                        pending[batch_idx] = new_tid
                        started_at[batch_idx] = time.monotonic()
                        last_status.pop(batch_idx, None)
                        if on_progress:
                            on_progress(
                                f"Batch {batch_idx + 1} stalled >{int(self.per_task_timeout_s)}s; "
                                f"resubmitted as task_id={new_tid}"
                            )
                    else:
                        if on_progress:
                            on_progress(
                                f"Batch {batch_idx + 1} stalled twice; falling back to same-space "
                                f"sync {self._query_model} for {len(batch)} items..."
                            )
                        fb_vecs, fb_tokens = self._embed_sync_texts(
                            batch, text_type="document", on_progress=on_progress
                        )
                        if on_batch_done is not None:
                            on_batch_done(start, fb_vecs)
                        batch_results[batch_idx] = fb_vecs
                        total_tokens += fb_tokens
                        del pending[batch_idx]

            if not pending:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"DashScope async tasks timed out after {self.poll_timeout_s}s: {pending}"
                )
            time.sleep(self.poll_interval_s)

        ordered_parts = [batch_results[i] for i in range(total_batches)]
        return np.vstack(ordered_parts).astype(np.float32), total_tokens

    def embed_query(self, text: str) -> tuple[np.ndarray, int]:
        """Embed a single online query via same-space synchronous endpoint (text-embedding-v2)."""
        cleaned = sanitize_single_line_text(text, max_chars=self.max_chars_per_line)
        vecs, tokens = self._embed_sync_texts([cleaned], text_type="query")
        return vecs[0], tokens


class OpenAICompatibleEmbedder:
    """Synchronous OpenAI-compatible /embeddings client (supports text-embedding-v4/v2/etc.)."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        batch_size: int = 10,
        dimensions: int | None = None,
        max_chars_per_line: int = 2000,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self.batch_size = max(1, batch_size)
        self.dimensions = dimensions
        self.max_chars_per_line = max_chars_per_line
        self._owns_client = http_client is None
        self.client = http_client or httpx.Client(timeout=60.0, follow_redirects=True)

    @property
    def document_model(self) -> str:
        return self._model

    @property
    def query_model(self) -> str:
        return self._model

    def _call_batch(self, batch: Sequence[str]) -> tuple[np.ndarray, int]:
        url = f"{self._base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: dict = {
            "model": self._model,
            "input": list(batch),
            "encoding_format": "float",
        }
        # Only pass dimensions for models that support dynamic Matryoshka dims (v3/v4).
        if self.dimensions and any(tag in self._model.lower() for tag in ("v3", "v4", "3-small", "3-large")):
            payload["dimensions"] = self.dimensions

        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = self.client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                body = resp.json()
                items = sorted(body["data"], key=lambda x: int(x["index"]))
                vecs = np.asarray([item["embedding"] for item in items], dtype=np.float32)
                tokens = int((body.get("usage") or {}).get("total_tokens", 0) or 0)
                return l2_normalize(vecs), tokens
            except Exception as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"Sync embedding request failed: {last_err}")

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        on_progress: Callable[[str], None] | None = None,
        on_batch_done: Callable[[int, np.ndarray], None] | None = None,
    ) -> tuple[np.ndarray, int]:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32), 0
        sanitized = [sanitize_single_line_text(t, max_chars=self.max_chars_per_line) for t in texts]
        parts: list[np.ndarray] = []
        total_tokens = 0
        for i in range(0, len(sanitized), self.batch_size):
            batch = sanitized[i : i + self.batch_size]
            vecs, tokens = self._call_batch(batch)
            if on_batch_done is not None:
                on_batch_done(i, vecs)
            parts.append(vecs)
            total_tokens += tokens
            if on_progress and (i == 0 or (i // self.batch_size) % 20 == 0):
                on_progress(f"Embedded {min(i + len(batch), len(sanitized))}/{len(sanitized)} chunks")
        return np.vstack(parts).astype(np.float32), total_tokens

    def embed_query(self, text: str) -> tuple[np.ndarray, int]:
        vecs, tokens = self._call_batch([sanitize_single_line_text(text, max_chars=self.max_chars_per_line)])
        return vecs[0], tokens


def create_embedder(settings: AppSettings) -> EmbeddingClient:
    """Instantiate the appropriate embedding client based on AppSettings."""
    if not settings.embedding_configured:
        raise RuntimeError("Embedding API key is not configured in environment / .env")

    if settings.is_async_embedding:
        return DashScopeAsyncEmbedder(
            api_key=settings.embedding_api_key,
            model=settings.embedding_model,
            query_model=settings.effective_query_embedding_model,
            compatible_base_url=settings.embedding_base_url,
            native_api_base=settings.dashscope_api_base,
        )

    return OpenAICompatibleEmbedder(
        api_key=settings.embedding_api_key,
        base_url=settings.embedding_base_url,
        model=settings.embedding_model,
        batch_size=settings.effective_embedding_batch_size,
        dimensions=settings.embedding_dimensions,
    )
