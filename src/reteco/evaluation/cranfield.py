"""Isolated evaluation module for the Cranfield benchmark (`MAP, P, R, F1`).

Evaluates over the full Cranfield dataset (1,400 documents / 225 queries)
without fixed `@k` truncation:
- `MAP`: Mean Average Precision over the full ranked list (`pytrec_eval` `map`).
- `P`, `R`, `F1`: Full-set Precision, Recall, and F1 (`set_P`, `set_recall`,
  `set_F` in `pytrec_eval`) over the retrieved set per query (optionally
  filtered by `--score-threshold` or `--positive-only`).

Strictly isolated from `reteco_data/`, RETECO `runs/<run_id>/summary.json`,
and `src/reteco/utilities/`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytrec_eval

from reteco.config import Settings, get_settings
from reteco.data_loader import (
    load_corpus_map,
    load_cranfield_corpus,
    load_cranfield_qrels,
    load_cranfield_queries,
    restrict_qrels_to_corpus,
)
from reteco.evaluation.eval_runner import validate_trec_file
from reteco.evaluation.trec_io import read_trec_run, trec_to_score_dict, write_trec_run
from reteco.indexing.bm25_indexer import AnalyzeFn, BM25Indexer
from reteco.indexing.dense_indexer import DenseIndexer, EmbedFn
from reteco.models import ExperimentRecord, ProcessedQuery
from reteco.mornitoring import log_experiment
from reteco.ranking.fusion import fuse_trec_files
from reteco.ranking.reranker import CrossEncoderReranker, PairScoreFn
from reteco.retrieval.bm25 import BM25Retriever
from reteco.retrieval.dense import DenseRetriever


def _filter_results_by_threshold(
    results: dict[str, dict[str, float]],
    score_threshold: float | None = None,
    positive_only: bool = False,
) -> dict[str, dict[str, float]]:
    """Filter per-query retrieved documents by score threshold (not @k)."""
    if score_threshold is None and not positive_only:
        return results

    filtered: dict[str, dict[str, float]] = {}
    for qid, doc_scores in results.items():
        kept: dict[str, float] = {}
        for doc_id, score in doc_scores.items():
            if positive_only and score <= 0.0:
                continue
            if score_threshold is not None and score < score_threshold:
                continue
            kept[doc_id] = score
        filtered[qid] = kept
    return filtered


def _compute_set_prf(
    results: dict[str, dict[str, float]],
    qrels: dict[str, dict[str, int]],
) -> tuple[float, float, float, float]:
    """Compute macro-averaged full-set `P`, `R`, `F1`, and avg retrieved count."""
    qids = list(qrels.keys())
    if not qids:
        return 0.0, 0.0, 0.0, 0.0

    p_sum = 0.0
    r_sum = 0.0
    f1_sum = 0.0
    ret_sum = 0

    for qid in qids:
        relevant = {d for d, rel in qrels[qid].items() if rel > 0}
        retrieved = set(results.get(qid, {}).keys())
        ret_sum += len(retrieved)
        tp = len(retrieved & relevant)
        p = (tp / len(retrieved)) if retrieved else 0.0
        r = (tp / len(relevant)) if relevant else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
        p_sum += p
        r_sum += r
        f1_sum += f1

    n = len(qids)
    return p_sum / n, r_sum / n, f1_sum / n, ret_sum / n


def _sweep_best_f1_threshold(
    results: dict[str, dict[str, float]],
    qrels: dict[str, dict[str, int]],
    num_steps: int = 40,
) -> dict[str, float]:
    """Find the global score threshold maximizing macro full-set F1."""
    all_scores = [
        score
        for qid in qrels
        for score in results.get(qid, {}).values()
    ]
    if not all_scores:
        return {"threshold": 0.0, "P": 0.0, "R": 0.0, "F1": 0.0, "avg_retrieved": 0.0}

    lo, hi = min(all_scores), max(all_scores)
    if lo == hi:
        p, r, f1, avg_ret = _compute_set_prf(results, qrels)
        return {
            "threshold": round(lo, 6),
            "P": round(p, 5),
            "R": round(r, 5),
            "F1": round(f1, 5),
            "avg_retrieved": round(avg_ret, 2),
        }

    step = (hi - lo) / num_steps
    best: dict[str, float] = {"threshold": lo, "P": 0.0, "R": 0.0, "F1": -1.0, "avg_retrieved": 0.0}
    for i in range(num_steps + 1):
        thr = lo + i * step
        sub = _filter_results_by_threshold(results, score_threshold=thr)
        p, r, f1, avg_ret = _compute_set_prf(sub, qrels)
        if f1 > best["F1"]:
            best = {
                "threshold": round(thr, 6),
                "P": round(p, 5),
                "R": round(r, 5),
                "F1": round(f1, 5),
                "avg_retrieved": round(avg_ret, 2),
            }
    return best


def calculate_cranfield_metrics(
    results: dict[str, dict[str, float]],
    qrels: dict[str, dict[str, int]],
    score_threshold: float | None = None,
    positive_only: bool = False,
) -> dict[str, Any]:
    """Compute mandatory Cranfield metrics (`MAP, P, R, F1`) over the full dataset.

    - `MAP` and `Rprec` are computed via `pytrec_eval` across the entire ranked list
      in `results` (no `@k` cutoff).
    - `P`, `R`, `F1` are computed over the full retrieved set per query (`set_P`,
      `set_recall`, `set_F` — no `@k` cutoff), filtered by `score_threshold` or
      `positive_only` when provided.
    """
    full_evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"map", "Rprec"})
    full_scores = full_evaluator.evaluate(results)
    if not full_scores:
        return {}

    n = len(full_scores)
    map_full = sum(s["map"] for s in full_scores.values()) / n
    rprec = sum(s["Rprec"] for s in full_scores.values()) / n

    set_results = _filter_results_by_threshold(
        results,
        score_threshold=score_threshold,
        positive_only=positive_only,
    )
    set_evaluator = pytrec_eval.RelevanceEvaluator(
        qrels, {"set_P", "set_recall", "set_F"}
    )
    set_scores = set_evaluator.evaluate(set_results)
    p_full = sum(s["set_P"] for s in set_scores.values()) / len(set_scores)
    r_full = sum(s["set_recall"] for s in set_scores.values()) / len(set_scores)
    f1_full = sum(s["set_F"] for s in set_scores.values()) / len(set_scores)
    _, _, _, avg_ret = _compute_set_prf(set_results, qrels)

    out: dict[str, Any] = {
        "dataset": "cranfield",
        "evaluation_scope": "full_dataset_no_k",
        "num_queries": n,
        "MAP": round(map_full, 5),
        "P": round(p_full, 5),
        "R": round(r_full, 5),
        "F1": round(f1_full, 5),
        "Rprec": round(rprec, 5),
        "score_threshold": score_threshold,
        "positive_only": positive_only,
        "avg_retrieved_per_query": round(avg_ret, 2),
    }
    if score_threshold is None and not positive_only:
        out["best_threshold_sweep"] = _sweep_best_f1_threshold(results, qrels)
    return out


def _cranfield_run_dir(run_id: str, settings: Settings) -> Path:
    return settings.runs_dir / "cranfield" / run_id


def _cranfield_index_dir(settings: Settings) -> Path:
    return settings.artifacts_dir / "cranfield" / f"dense_{settings.dense_model_name}"


def _cranfield_bm25_index_dir(settings: Settings) -> Path:
    return settings.artifacts_dir / "cranfield" / "bm25_lucene"


def run_cranfield_bm25(
    run_id: str = "cranfield_bm25",
    top_k: int | None = None,
    score_threshold: float | None = None,
    positive_only: bool = False,
    force: bool = False,
    settings: Settings | None = None,
    analyzer_fn: AnalyzeFn | None = None,
) -> dict[str, Any]:
    """Index all Cranfield docs with Lucene BM25, retrieve full ranking, and score MAP/P/R/F1."""
    cfg = settings or get_settings()
    run_dir = _cranfield_run_dir(run_id, cfg)
    run_path = run_dir / "run.trec"
    index_dir = _cranfield_bm25_index_dir(cfg)

    corpus = load_cranfield_corpus(cfg)
    effective_top_k = top_k if top_k is not None else len(corpus)
    indexer = BM25Indexer(settings=cfg, analyzer_fn=analyzer_fn)
    index_stats = indexer.build_index(
        documents=corpus,
        index_dir=index_dir,
        domain="cranfield",
        force=force,
        compute_term_stats=analyzer_fn is None,
    )

    if not run_path.is_file() or force:
        raw_queries = load_cranfield_queries(cfg)
        queries = [
            ProcessedQuery(
                qid=qid,
                domain="cranfield",
                split="test",
                query_mode="raw",
                text=qtext,
                original_query=qtext,
                turn_id=1,
            )
            for qid, qtext in raw_queries
        ]
        retriever = BM25Retriever(
            index_dir=index_dir,
            run_id=run_id,
            settings=cfg,
            analyzer_fn=analyzer_fn,
        )
        try:
            results = retriever.retrieve(queries, top_k=effective_top_k)
        finally:
            retriever.close()
        write_trec_run(run_path, results, run_id=run_id, top_k=effective_top_k)

    return evaluate_cranfield_run(
        run_id=run_id,
        score_threshold=score_threshold,
        positive_only=positive_only,
        settings=cfg,
        extra_meta={"index_stats": index_stats.model_dump()},
    )


def run_cranfield_dense(
    run_id: str = "cranfield_dense",
    top_k: int | None = None,
    score_threshold: float | None = None,
    positive_only: bool = False,
    force: bool = False,
    settings: Settings | None = None,
    embed_fn: EmbedFn | None = None,
) -> dict[str, Any]:
    """Index all Cranfield docs, retrieve full ranking (all 1,400 docs), and score MAP/P/R/F1."""
    cfg = settings or get_settings()
    run_dir = _cranfield_run_dir(run_id, cfg)
    run_path = run_dir / "run.trec"
    index_dir = _cranfield_index_dir(cfg)

    corpus = load_cranfield_corpus(cfg)
    effective_top_k = top_k if top_k is not None else len(corpus)
    indexer = DenseIndexer(settings=cfg, embed_fn=embed_fn)
    index_stats = indexer.build_index(
        documents=corpus,
        index_dir=index_dir,
        domain="cranfield",
        force=force,
    )

    if not run_path.is_file() or force:
        raw_queries = load_cranfield_queries(cfg)
        queries = [
            ProcessedQuery(
                qid=qid,
                domain="cranfield",
                split="test",
                query_mode="raw",
                text=qtext,
                original_query=qtext,
                turn_id=1,
            )
            for qid, qtext in raw_queries
        ]
        q_cache = cfg.artifacts_dir / "cranfield" / f"queries_{cfg.dense_model_name}.npy"
        retriever = DenseRetriever(
            index_dir=index_dir,
            run_id=run_id,
            settings=cfg,
            embed_fn=embed_fn,
            query_embed_cache_path=q_cache,
            force_query_embed=force,
        )
        try:
            results = retriever.retrieve(queries, top_k=effective_top_k)
        finally:
            retriever.close()
        write_trec_run(run_path, results, run_id=run_id, top_k=effective_top_k)

    return evaluate_cranfield_run(
        run_id=run_id,
        score_threshold=score_threshold,
        positive_only=positive_only,
        settings=cfg,
        extra_meta={"index_stats": index_stats.model_dump()},
    )


def run_cranfield_fuse(
    run_a: str,
    run_b: str,
    run_id: str | None = None,
    alpha: float | None = None,
    k_rrf: int | None = None,
    top_k: int | None = None,
    score_threshold: float | None = None,
    positive_only: bool = False,
    force: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run Weighted RRF on two existing Cranfield `run.trec` files over full corpus."""
    cfg = settings or get_settings()
    effective_alpha = alpha if alpha is not None else cfg.rrf_alpha
    effective_k_rrf = k_rrf if k_rrf is not None else cfg.rrf_k
    effective_top_k = top_k if top_k is not None else len(load_cranfield_corpus(cfg))
    resolved_id = (
        run_id
        or f"cranfield_fuse_{run_a}_{run_b}_a{effective_alpha:g}_k{effective_k_rrf}"
    )
    run_a_path = _cranfield_run_dir(run_a, cfg) / "run.trec"
    run_b_path = _cranfield_run_dir(run_b, cfg) / "run.trec"
    out_path = _cranfield_run_dir(resolved_id, cfg) / "run.trec"

    if not out_path.is_file() or force:
        fuse_trec_files(
            run_a_path=run_a_path,
            run_b_path=run_b_path,
            out_path=out_path,
            run_id=resolved_id,
            alpha=effective_alpha,
            k_rrf=effective_k_rrf,
            top_k=effective_top_k,
        )

    return evaluate_cranfield_run(
        run_id=resolved_id,
        score_threshold=score_threshold,
        positive_only=positive_only,
        settings=cfg,
        extra_meta={
            "run_a": run_a,
            "run_b": run_b,
            "alpha": effective_alpha,
            "k_rrf": effective_k_rrf,
        },
    )


def run_cranfield_rerank(
    source_run_id: str,
    run_id: str | None = None,
    top_k: int | None = None,
    score_threshold: float | None = None,
    positive_only: bool = False,
    reranker_model: str | None = None,
    api_url: str | None = None,
    api_key: str | None = None,
    batch_size: int | None = None,
    max_length: int | None = None,
    dtype: str | None = None,
    instruct: str | None = None,
    force: bool = False,
    settings: Settings | None = None,
    score_fn: PairScoreFn | None = None,
) -> dict[str, Any]:
    """Rerank Top-K candidates of a Cranfield run while preserving full-dataset tail."""
    cfg = settings or get_settings()
    effective_top_k = top_k if top_k is not None else cfg.rerank_top_k
    raw_instruct = instruct if instruct is not None else cfg.rerank_instruct
    effective_instruct = (
        raw_instruct.strip() if raw_instruct and raw_instruct.strip() else None
    )
    resolved_id = run_id or f"{source_run_id}_rerank{effective_top_k}"
    in_path = _cranfield_run_dir(source_run_id, cfg) / "run.trec"
    out_path = _cranfield_run_dir(resolved_id, cfg) / "run.trec"

    if not in_path.is_file():
        raise FileNotFoundError(f"Cranfield source run.trec not found: {in_path}")

    if not out_path.is_file() or force:
        queries_by_qid = dict(load_cranfield_queries(cfg))
        corpus_path = cfg.cranfield_data_dir / "documents.jsonl"
        reranker = CrossEncoderReranker(
            settings=cfg,
            model_name=reranker_model,
            score_fn=score_fn,
            batch_size=batch_size,
            max_length=max_length,
            dtype=dtype,
            api_url=api_url,
            api_key=api_key,
            instruct=effective_instruct,
        )
        try:
            reranker.rerank_trec_file(
                in_run_path=in_path,
                out_run_path=out_path,
                queries_by_qid=queries_by_qid,
                corpus_path=corpus_path,
                run_id=resolved_id,
                top_k=effective_top_k,
                doc_key="doc_id",
                keep_tail=True,
            )
        finally:
            reranker.close()

    return evaluate_cranfield_run(
        run_id=resolved_id,
        score_threshold=score_threshold,
        positive_only=positive_only,
        settings=cfg,
        extra_meta={
            "source_run": source_run_id,
            "rerank_top_k": effective_top_k,
            "reranker_model": reranker_model or cfg.reranker_model_name,
            "rerank_instruct": effective_instruct,
        },
    )


def evaluate_cranfield_run(
    run_id: str,
    score_threshold: float | None = None,
    positive_only: bool = False,
    settings: Settings | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and score an isolated Cranfield run over the full dataset."""
    cfg = settings or get_settings()
    run_dir = _cranfield_run_dir(run_id, cfg)
    run_path = run_dir / "run.trec"
    corpus_path = cfg.cranfield_data_dir / "documents.jsonl"
    qrels_path = cfg.cranfield_data_dir / "qrels.txt"

    validate_trec_file(
        run_path=run_path,
        qrels_path=qrels_path,
        corpus_path=corpus_path,
        doc_key="doc_id",
        settings=cfg,
    )

    corpus_ids = set(load_corpus_map(corpus_path, doc_key="doc_id").keys())
    qrels = restrict_qrels_to_corpus(load_cranfield_qrels(cfg), corpus_ids)
    run_scores = trec_to_score_dict(read_trec_run(run_path))
    run_scores = {q: v for q, v in run_scores.items() if q in qrels}

    metrics = calculate_cranfield_metrics(
        run_scores,
        qrels,
        score_threshold=score_threshold,
        positive_only=positive_only,
    )
    metrics["run_id"] = run_id
    if extra_meta:
        metrics.update(extra_meta)

    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    model_versions: dict[str, str] = {}
    if extra_meta and "reranker_model" in extra_meta:
        model_versions["reranker"] = str(extra_meta["reranker_model"])
    elif extra_meta and "index_stats" in extra_meta:
        idx_type = str(extra_meta["index_stats"].get("index_type", ""))
        if "bm25" in idx_type:
            model_versions["bm25"] = "lucene-pyserini"
        else:
            model_versions["dense"] = cfg.dense_model_name

    log_experiment(
        ExperimentRecord(
            run_id=run_id,
            stage="cranfield",
            split="cranfield",
            api_date=datetime.now(timezone.utc).date().isoformat(),
            model_versions=model_versions,
            ranking_config=extra_meta or {},
            random_seed=cfg.random_seed,
            macro_metrics=metrics,
        ),
        settings=cfg,
    )
    return metrics
