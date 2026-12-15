"""Dense corpus indexer using Voyage AI embeddings and FAISS IndexFlatIP."""

from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from tqdm import tqdm

from reteco.config import Settings, get_settings
from reteco.models import Document, IndexStats

EmbedFn = Callable[[list[str], str], list[list[float]]]


def _require_faiss() -> Any:
    """Import faiss with a clear installation error if missing."""
    try:
        import faiss  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "faiss-cpu is required for dense indexing and retrieval. "
            "Install dependencies with `uv sync`."
        ) from exc
    return faiss


def create_voyage_embed_fn(
    model_name: str,
    api_key: str | None = None,
    max_retries: int = 6,
    output_dimension: int | None = None,
) -> EmbedFn:
    """Create a retry-enabled Voyage AI embedding function."""
    try:
        import voyageai  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "voyageai is required for dense indexing and retrieval. "
            "Install dependencies with `uv sync`."
        ) from exc

    resolved_key = (api_key or os.getenv("VOYAGE_API_KEY") or "").strip()
    if not resolved_key or resolved_key == "your_voyage_api_key_here":
        raise ValueError(
            "VOYAGE_API_KEY is missing or still set to the placeholder in `.env`. "
            "Set a valid Voyage AI API key in `.env`."
        )

    client = voyageai.Client(api_key=resolved_key)
    non_retryable = tuple(
        err_cls
        for name in ("AuthenticationError", "InvalidRequestError", "PermissionError")
        if (err_cls := getattr(getattr(voyageai, "error", None), name, None)) is not None
    )

    def _embed(texts: list[str], input_type: str) -> list[list[float]]:
        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                embed_kwargs: dict[str, Any] = {
                    "texts": texts,
                    "model": model_name,
                    "input_type": input_type,
                    "truncation": True,
                }
                if output_dimension is not None:
                    embed_kwargs["output_dimension"] = output_dimension
                resp = client.embed(**embed_kwargs)
                return resp.embeddings
            except non_retryable as exc:
                if "max allowed tokens" in str(exc).lower() and len(texts) > 1:
                    mid = len(texts) // 2
                    return _embed(texts[:mid], input_type) + _embed(
                        texts[mid:], input_type
                    )
                raise
            except Exception as exc:  # pragma: no cover - network retry path
                last_err = exc
                if attempt == max_retries - 1:
                    break
                sleep_sec = min(60.0, (2.0**attempt) + 0.25)
                time.sleep(sleep_sec)
        raise RuntimeError(
            f"Voyage AI embed failed after {max_retries} attempts: {last_err}"
        ) from last_err

    return _embed


def _sanitize_text(text: str) -> str:
    """Ensure every text sent to the embedding API is non-empty."""
    cleaned = text.strip()
    return cleaned if cleaned else "[empty]"


def _estimate_tokens(text: str) -> int:
    """Conservative token estimate (~3 chars/token) to respect API per-batch limits."""
    return max(1, len(text) // 3)


def _iter_token_bounded_batches(
    texts: Sequence[str],
    max_batch_size: int,
    max_batch_tokens: int,
) -> list[tuple[int, int]]:
    """Partition `texts` into `(start, end)` slices respecting size & token budgets."""
    batches: list[tuple[int, int]] = []
    n = len(texts)
    start = 0
    while start < n:
        end = start
        token_sum = 0
        while end < n and (end - start) < max_batch_size:
            est = _estimate_tokens(texts[end])
            if end > start and token_sum + est > max_batch_tokens:
                break
            token_sum += est
            end += 1
        batches.append((start, end))
        start = end
    return batches


def index_is_cached(index_dir: Path) -> bool:
    """Return True if a completed FAISS index and doc_ids mapping already exist."""
    return (
        (index_dir / "faiss.index").is_file()
        and (index_dir / "doc_ids.json").is_file()
    )


def _dir_size_bytes(path: Path) -> int:
    """Compute total size of index artifacts in `path`."""
    total = 0
    for name in ("faiss.index", "doc_ids.json", "index_stats.json"):
        fp = path / name
        if fp.is_file():
            total += fp.stat().st_size
    return total


class DenseIndexer:
    """Builds per-domain L2-normalized FAISS IndexFlatIP from document corpora."""

    def __init__(
        self,
        settings: Settings | None = None,
        embed_fn: EmbedFn | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._embed_fn = embed_fn

    def _get_embed_fn(self) -> EmbedFn:
        if self._embed_fn is None:
            self._embed_fn = create_voyage_embed_fn(
                model_name=self.settings.dense_model_name,
                api_key=self.settings.voyage_api_key,
                max_retries=self.settings.dense_max_retries,
                output_dimension=self.settings.dense_dim,
            )
        return self._embed_fn

    def build_index(
        self,
        documents: list[Document],
        index_dir: Path,
        domain: str,
        force: bool = False,
        keep_checkpoints: bool = False,
    ) -> IndexStats:
        """Encode `documents` and build `faiss.IndexFlatIP` with batch checkpointing."""
        faiss = _require_faiss()
        stats_path = index_dir / "index_stats.json"

        if not force and index_is_cached(index_dir) and stats_path.is_file():
            with stats_path.open("r", encoding="utf-8") as fh:
                return IndexStats.model_validate_json(fh.read())

        if not documents:
            raise ValueError(f"Cannot build dense index for '{domain}': empty corpus.")

        index_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = index_dir / "checkpoints"
        if force and ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        doc_ids = [doc.doc_id for doc in documents]
        texts = [_sanitize_text(doc.content) for doc in documents]

        batches = _iter_token_bounded_batches(
            texts,
            max_batch_size=self.settings.dense_batch_size,
            max_batch_tokens=self.settings.dense_max_batch_tokens,
        )

        embed_fn = self._get_embed_fn()
        index: faiss.IndexFlatIP | None = None
        dim = 0

        for batch_idx, (start, end) in enumerate(
            tqdm(batches, desc=f"  dense embed [{domain}]", unit="batch", leave=False)
        ):
            ckpt_file = ckpt_dir / f"batch_{batch_idx:05d}_{start}_{end}.npy"
            arr: np.ndarray | None = None
            if ckpt_file.is_file() and not force:
                loaded = np.load(ckpt_file)
                if loaded.shape[0] == (end - start):
                    arr = loaded

            if arr is None:
                vectors = embed_fn(texts[start:end], "document")
                arr = np.asarray(vectors, dtype=np.float32)
                if arr.ndim != 2 or arr.shape[0] != (end - start):
                    raise ValueError(
                        f"Unexpected embedding shape {arr.shape} for batch {start}:{end}"
                    )
                tmp_ckpt = ckpt_file.with_suffix(".tmp.npy")
                np.save(tmp_ckpt, arr)
                tmp_ckpt.replace(ckpt_file)

            arr = np.ascontiguousarray(arr, dtype=np.float32)
            faiss.normalize_L2(arr)
            if index is None:
                dim = int(arr.shape[1])
                index = faiss.IndexFlatIP(dim)
            index.add(arr)

        assert index is not None

        index_file = index_dir / "faiss.index"
        tmp_index = index_dir / "faiss.index.tmp"
        faiss.write_index(index, str(tmp_index))
        tmp_index.replace(index_file)

        doc_ids_file = index_dir / "doc_ids.json"
        tmp_doc_ids = index_dir / "doc_ids.json.tmp"
        with tmp_doc_ids.open("w", encoding="utf-8") as fh:
            json.dump(doc_ids, fh)
        tmp_doc_ids.replace(doc_ids_file)

        elapsed = round(time.perf_counter() - t0, 3)
        if not keep_checkpoints and ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)

        stats = IndexStats(
            domain=domain,
            index_type="faiss.IndexFlatIP",
            model_name=self.settings.dense_model_name,
            doc_count=len(doc_ids),
            dim=dim,
            index_time_sec=elapsed,
            index_size_bytes=_dir_size_bytes(index_dir),
            extra={
                "normalized": True,
                "metric": "cosine_via_inner_product",
                "api_date": datetime.now(timezone.utc).date().isoformat(),
            },
        )
        tmp_stats = stats_path.with_suffix(".json.tmp")
        tmp_stats.write_text(stats.model_dump_json(indent=2), encoding="utf-8")
        tmp_stats.replace(stats_path)
        return stats
