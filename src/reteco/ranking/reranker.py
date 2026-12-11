"""Cross-Encoder reranker operating on Top-K candidates from an existing TREC run."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Callable, Sequence

from tqdm import tqdm

from reteco.config import Settings, get_settings
from reteco.evaluation.trec_io import read_trec_run, write_trec_run
from reteco.models import ScoredDoc

PairScoreFn = Callable[[list[tuple[str, str]]], list[float]]


def load_corpus_subset(
    corpus_path: Path,
    needed_doc_ids: set[str],
    doc_key: str = "doc_id",
) -> dict[str, str]:
    """Stream `documents.jsonl` and keep only documents needed for reranking."""
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")
    if not needed_doc_ids:
        return {}

    subset: dict[str, str] = {}
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            doc_id = str(row[doc_key])
            if doc_id in needed_doc_ids:
                subset[doc_id] = row["content"]
                if len(subset) == len(needed_doc_ids):
                    break
    return subset


def create_cross_encoder_score_fn(
    model_name: str,
    max_length: int = 512,
    batch_size: int = 32,
    device: str | None = None,
) -> tuple[PairScoreFn, Callable[[], None]]:
    """Initialize a Sentence-Transformers CrossEncoder scorer and cleanup hook."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "torch is required for Cross-Encoder reranking. Install with `uv sync`."
        ) from exc

    try:
        from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is required for Cross-Encoder reranking. "
            "Install dependencies with `uv sync`."
        ) from exc

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model: Any = CrossEncoder(
        model_name,
        max_length=max_length,
        device=resolved_device,
    )

    def _score(pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        with torch.inference_mode():
            preds = model.predict(
                pairs,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        return [float(x) for x in preds]

    def _cleanup() -> None:
        nonlocal model
        model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return _score, _cleanup


class CrossEncoderReranker:
    """Reranks Top-K candidates per query from an existing run using Cross-Encoder."""

    def __init__(
        self,
        settings: Settings | None = None,
        model_name: str | None = None,
        score_fn: PairScoreFn | None = None,
        batch_size: int | None = None,
        max_length: int | None = None,
        device: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_name = model_name or self.settings.reranker_model_name
        self.batch_size = batch_size or self.settings.rerank_batch_size
        self.max_length = max_length or self.settings.rerank_max_length
        self.device = device or self.settings.rerank_device
        self._score_fn = score_fn
        self._cleanup_fn: Callable[[], None] | None = None

    def _get_score_fn(self) -> PairScoreFn:
        if self._score_fn is None:
            self._score_fn, self._cleanup_fn = create_cross_encoder_score_fn(
                model_name=self.model_name,
                max_length=self.max_length,
                batch_size=self.batch_size,
                device=self.device,
            )
        return self._score_fn

    def rerank_run(
        self,
        run_results: dict[str, list[ScoredDoc]],
        queries_by_qid: dict[str, str],
        docs_by_id: dict[str, str],
        run_id: str,
        top_k: int = 50,
        keep_tail: bool = True,
    ) -> dict[str, list[ScoredDoc]]:
        """Rerank Top-K candidates per query and preserve monotonic tail if requested."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        score_fn = self._get_score_fn()
        reranked: dict[str, list[ScoredDoc]] = {}

        # Flatten Top-K pairs across queries for efficient batched GPU scoring
        flat_pairs: list[tuple[str, str]] = []
        slice_spans: list[tuple[str, int, int, list[ScoredDoc], list[ScoredDoc]]] = []

        for qid, candidates in run_results.items():
            if qid not in queries_by_qid:
                raise KeyError(f"Query text missing for qid '{qid}' during reranking.")
            query_text = queries_by_qid[qid]
            head = candidates[:top_k]
            tail = candidates[top_k:] if keep_tail else []

            start = len(flat_pairs)
            valid_head: list[ScoredDoc] = []
            for cand in head:
                doc_text = docs_by_id.get(cand.doc_id)
                if doc_text is None:
                    raise KeyError(
                        f"Document content missing for doc_id '{cand.doc_id}' (qid='{qid}')."
                    )
                flat_pairs.append((query_text, doc_text))
                valid_head.append(cand)
            end = len(flat_pairs)
            slice_spans.append((qid, start, end, valid_head, tail))

        all_scores: list[float] = []
        for start in tqdm(
            range(0, len(flat_pairs), self.batch_size),
            desc="  cross-encoder rerank",
            unit="batch",
            leave=False,
        ):
            batch_pairs = flat_pairs[start : start + self.batch_size]
            all_scores.extend(score_fn(batch_pairs))

        for qid, start, end, head_docs, tail_docs in slice_spans:
            head_scores = all_scores[start:end]
            scored_head = [
                (cand.doc_id, float(score))
                for cand, score in zip(head_docs, head_scores)
            ]
            scored_head.sort(key=lambda x: (-x[1], x[0]))

            combined: list[tuple[str, float]] = list(scored_head)
            if tail_docs:
                min_head_score = min((s for _, s in scored_head), default=0.0)
                seen = {doc_id for doc_id, _ in scored_head}
                offset = 0
                for cand in tail_docs:
                    if cand.doc_id in seen:
                        continue
                    seen.add(cand.doc_id)
                    offset += 1
                    # Keep original tail order strictly below every reranked Top-K score
                    combined.append((cand.doc_id, min_head_score - 1.0 - offset * 1e-4))

            reranked[qid] = [
                ScoredDoc(
                    qid=qid,
                    doc_id=doc_id,
                    rank=rank,
                    score=score,
                    run_id=run_id,
                )
                for rank, (doc_id, score) in enumerate(combined, start=1)
            ]

        return reranked

    def rerank_trec_file(
        self,
        in_run_path: Path,
        out_run_path: Path,
        queries_by_qid: dict[str, str],
        corpus_path: Path,
        run_id: str,
        top_k: int = 50,
        doc_key: str = "doc_id",
        keep_tail: bool = True,
    ) -> Path:
        """Read an existing `run.trec`, rerank Top-K candidates, and write new TREC run."""
        if not in_run_path.is_file():
            raise FileNotFoundError(f"Input run.trec not found: {in_run_path}")

        run_results = read_trec_run(in_run_path)
        needed_doc_ids = {
            cand.doc_id
            for candidates in run_results.values()
            for cand in candidates[:top_k]
        }
        docs_by_id = load_corpus_subset(
            corpus_path=corpus_path,
            needed_doc_ids=needed_doc_ids,
            doc_key=doc_key,
        )
        reranked = self.rerank_run(
            run_results=run_results,
            queries_by_qid=queries_by_qid,
            docs_by_id=docs_by_id,
            run_id=run_id,
            top_k=top_k,
            keep_tail=keep_tail,
        )
        return write_trec_run(out_run_path, reranked, run_id=run_id)

    def close(self) -> None:
        """Release Cross-Encoder model and CUDA memory."""
        if self._cleanup_fn is not None:
            self._cleanup_fn()
            self._cleanup_fn = None
        gc.collect()
