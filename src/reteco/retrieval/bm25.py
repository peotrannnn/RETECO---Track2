"""Lexical BM25 retriever querying a cached per-domain Lucene/Gensim index."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from reteco.config import Settings, get_settings
from reteco.indexing.bm25_indexer import (
    AnalyzeFn,
    bm25_index_is_cached,
    create_lucene_analyzer_fn,
)
from reteco.models import ProcessedQuery, ScoredDoc
from reteco.retrieval.base import BaseRetriever


class BM25Retriever(BaseRetriever):
    """Exact Lucene-analyzed Gensim BM25 retriever matching `official_baseline.py`."""

    run_tag = "bm25"

    def __init__(
        self,
        index_dir: Path,
        run_id: str = "bm25",
        settings: Settings | None = None,
        analyzer_fn: AnalyzeFn | None = None,
    ) -> None:
        from gensim.corpora import Dictionary
        from gensim.models import LuceneBM25Model
        from gensim.similarities import SparseMatrixSimilarity

        self.settings = settings or get_settings()
        self.index_dir = index_dir
        self.run_tag = run_id
        self._analyzer_fn = analyzer_fn

        if not bm25_index_is_cached(index_dir):
            raise FileNotFoundError(
                f"BM25 index artifacts missing in {index_dir}. "
                "Build the BM25 index first."
            )

        with (index_dir / "doc_ids.json").open("r", encoding="utf-8") as fh:
            self.doc_ids: list[str] = json.load(fh)

        self.dictionary: Any = Dictionary.load(str(index_dir / "dictionary.gensim"))
        self.index: Any = SparseMatrixSimilarity.load(
            str(index_dir / "similarity.gensim")
        )
        self.model: Any = LuceneBM25Model(
            dictionary=self.dictionary,
            k1=self.settings.bm25_k1,
            b=self.settings.bm25_b,
        )

        if len(self.index) != len(self.doc_ids):
            raise ValueError(
                f"BM25 index size ({len(self.index)}) != doc_ids length ({len(self.doc_ids)})"
            )

    def _get_analyzer_fn(self) -> AnalyzeFn:
        if self._analyzer_fn is None:
            self._analyzer_fn = create_lucene_analyzer_fn(
                stemming=True, stopwords=True
            )
        return self._analyzer_fn

    def retrieve(
        self,
        queries: list[ProcessedQuery],
        top_k: int = 1000,
    ) -> dict[str, list[ScoredDoc]]:
        """Retrieve up to `top_k` candidates per query using Lucene BM25."""
        if not queries:
            return {}

        analyze = self._get_analyzer_fn()
        n_docs = len(self.doc_ids)
        k = min(top_k, n_docs)
        sorted_zero_doc_indices: list[int] | None = None

        results: dict[str, list[ScoredDoc]] = {}
        for pq in tqdm(queries, desc=f"  bm25 search [{self.run_tag}]", unit="q", leave=False):
            toks = analyze(pq.text)
            bow = self.dictionary.doc2bow(toks)

            if not bow:
                if sorted_zero_doc_indices is None:
                    sorted_zero_doc_indices = sorted(
                        range(n_docs), key=lambda idx: self.doc_ids[idx]
                    )
                selected = [(self.doc_ids[idx], 0.0) for idx in sorted_zero_doc_indices[:k]]
            else:
                sims = np.asarray(self.index[self.model[bow]], dtype=np.float64)
                pos_indices = np.flatnonzero(sims > 0.0)
                pos_pairs = [
                    (self.doc_ids[int(idx)], float(sims[int(idx)]))
                    for idx in pos_indices
                ]
                pos_pairs.sort(key=lambda item: (-item[1], item[0]))
                selected = pos_pairs[:k]

                if len(selected) < k:
                    if sorted_zero_doc_indices is None:
                        sorted_zero_doc_indices = sorted(
                            range(n_docs), key=lambda idx: self.doc_ids[idx]
                        )
                    seen_ids = {doc_id for doc_id, _ in selected}
                    for idx in sorted_zero_doc_indices:
                        doc_id = self.doc_ids[idx]
                        if doc_id not in seen_ids:
                            selected.append((doc_id, 0.0))
                            if len(selected) >= k:
                                break

            results[pq.qid] = [
                ScoredDoc(
                    qid=pq.qid,
                    doc_id=doc_id,
                    rank=rank,
                    score=score,
                    run_id=self.run_tag,
                )
                for rank, (doc_id, score) in enumerate(selected, start=1)
            ]

        return results

    def close(self) -> None:
        """Release BM25 index, model, and analyzer from memory."""
        self.index = None
        self.model = None
        self.dictionary = None
        self.doc_ids = []
        self._analyzer_fn = None
        gc.collect()
