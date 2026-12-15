"""Dense semantic retriever querying a cached per-domain FAISS IndexFlatIP."""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from reteco.config import Settings, get_settings
from reteco.indexing.dense_indexer import (
    EmbedFn,
    _require_faiss,
    _sanitize_text,
    create_voyage_embed_fn,
)
from reteco.models import ProcessedQuery, ScoredDoc
from reteco.retrieval.base import BaseRetriever


class DenseRetriever(BaseRetriever):
    """Exact cosine similarity retriever backed by FAISS `IndexFlatIP`."""

    run_tag = "dense"

    def __init__(
        self,
        index_dir: Path,
        run_id: str = "dense",
        settings: Settings | None = None,
        embed_fn: EmbedFn | None = None,
        query_embed_cache_path: Path | None = None,
        force_query_embed: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.index_dir = index_dir
        self.run_tag = run_id
        self._embed_fn = embed_fn
        self.query_embed_cache_path = query_embed_cache_path
        self.force_query_embed = force_query_embed

        faiss = _require_faiss()
        index_path = index_dir / "faiss.index"
        doc_ids_path = index_dir / "doc_ids.json"
        if not index_path.is_file() or not doc_ids_path.is_file():
            raise FileNotFoundError(
                f"Dense index artifacts missing in {index_dir}. "
                "Build the dense index first."
            )

        self.index: Any = faiss.read_index(str(index_path))
        with doc_ids_path.open("r", encoding="utf-8") as fh:
            self.doc_ids: list[str] = json.load(fh)

        if self.index.ntotal != len(self.doc_ids):
            raise ValueError(
                f"FAISS index size ({self.index.ntotal}) != doc_ids length ({len(self.doc_ids)})"
            )

    def _get_embed_fn(self) -> EmbedFn:
        if self._embed_fn is None:
            self._embed_fn = create_voyage_embed_fn(
                model_name=self.settings.dense_model_name,
                api_key=self.settings.voyage_api_key,
                max_retries=self.settings.dense_max_retries,
                output_dimension=self.settings.dense_dim,
            )
        return self._embed_fn

    def _encode_queries(self, queries: list[ProcessedQuery]) -> np.ndarray:
        """Embed queries with `input_type='query'`, using optional disk cache."""
        qids = [q.qid for q in queries]
        texts = [_sanitize_text(q.text) for q in queries]
        texts_digest = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()

        if (
            self.query_embed_cache_path is not None
            and not self.force_query_embed
            and self.query_embed_cache_path.is_file()
        ):
            meta_path = self.query_embed_cache_path.with_suffix(".qids.json")
            if meta_path.is_file():
                cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                cache_matches = (
                    isinstance(cached_meta, dict)
                    and cached_meta.get("qids") == qids
                    and cached_meta.get("texts_sha256") == texts_digest
                ) or (isinstance(cached_meta, list) and cached_meta == qids)
                if cache_matches:
                    arr = np.load(self.query_embed_cache_path)
                    if arr.shape[0] == len(qids):
                        return np.ascontiguousarray(arr, dtype=np.float32)

        embed_fn = self._get_embed_fn()
        batch_size = max(1, self.settings.dense_query_batch_size)
        batches: list[np.ndarray] = []

        for start in tqdm(
            range(0, len(texts), batch_size),
            desc="  dense query embed",
            unit="batch",
            leave=False,
        ):
            vecs = embed_fn(texts[start : start + batch_size], "query")
            arr = np.asarray(vecs, dtype=np.float32)
            batches.append(arr)

        query_matrix = np.ascontiguousarray(np.vstack(batches), dtype=np.float32)
        faiss = _require_faiss()
        faiss.normalize_L2(query_matrix)

        if self.query_embed_cache_path is not None:
            self.query_embed_cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_npy = self.query_embed_cache_path.with_suffix(".tmp.npy")
            np.save(tmp_npy, query_matrix)
            tmp_npy.replace(self.query_embed_cache_path)
            meta_path = self.query_embed_cache_path.with_suffix(".qids.json")
            tmp_meta = meta_path.with_suffix(".tmp.json")
            tmp_meta.write_text(
                json.dumps({"qids": qids, "texts_sha256": texts_digest}),
                encoding="utf-8",
            )
            tmp_meta.replace(meta_path)

        return query_matrix

    def retrieve(
        self,
        queries: list[ProcessedQuery],
        top_k: int = 1000,
    ) -> dict[str, list[ScoredDoc]]:
        """Retrieve up to `top_k` candidates per query via exact FAISS IndexFlatIP."""
        if not queries:
            return {}

        k = min(top_k, len(self.doc_ids))
        query_vecs = self._encode_queries(queries)
        if query_vecs.shape[1] != self.index.d:
            raise ValueError(
                f"Query embedding dim ({query_vecs.shape[1]}) != index dim ({self.index.d})"
            )

        scores_mat, indices_mat = self.index.search(query_vecs, k)

        results: dict[str, list[ScoredDoc]] = {}
        for row_idx, pq in enumerate(queries):
            candidates: list[tuple[str, float]] = []
            seen: set[str] = set()
            for col_idx in range(k):
                doc_idx = int(indices_mat[row_idx, col_idx])
                if doc_idx < 0 or doc_idx >= len(self.doc_ids):
                    continue
                doc_id = self.doc_ids[doc_idx]
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                candidates.append((doc_id, float(scores_mat[row_idx, col_idx])))

            candidates.sort(key=lambda x: (-x[1], x[0]))
            results[pq.qid] = [
                ScoredDoc(
                    qid=pq.qid,
                    doc_id=doc_id,
                    rank=rank,
                    score=score,
                    run_id=self.run_tag,
                )
                for rank, (doc_id, score) in enumerate(candidates, start=1)
            ]
        return results

    def close(self) -> None:
        """Release FAISS index and doc IDs from memory."""
        self.index = None
        self.doc_ids = []
        gc.collect()
