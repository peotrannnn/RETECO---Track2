"""Weighted Reciprocal Rank Fusion (RRF) for combining two retrieval runs."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from reteco.evaluation.trec_io import read_trec_run, write_trec_run
from reteco.models import ScoredDoc


def fuse_runs(
    run_a: dict[str, list[ScoredDoc]],
    run_b: dict[str, list[ScoredDoc]],
    run_id: str,
    alpha: float = 0.5,
    k_rrf: int = 60,
    top_k: int = 1000,
) -> dict[str, list[ScoredDoc]]:
    """Combine two ranked runs via Weighted RRF.

    Formula:
        score_RRF(d, q) = alpha / (k_rrf + rank_A(d)) + (1 - alpha) / (k_rrf + rank_B(d))

    where `rank_m(d)` is 1-based rank in run `m`. If a document is absent from one
    run, its contribution from that run is 0.0.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    if k_rrf <= 0:
        raise ValueError(f"k_rrf must be positive, got {k_rrf}")

    weight_a = float(alpha)
    weight_b = 1.0 - weight_a

    all_qids = list(dict.fromkeys([*run_a.keys(), *run_b.keys()]))
    fused: dict[str, list[ScoredDoc]] = {}

    for qid in all_qids:
        scores: dict[str, float] = defaultdict(float)

        for rank_idx, doc in enumerate(run_a.get(qid, []), start=1):
            rank = doc.rank if doc.rank >= 1 else rank_idx
            scores[doc.doc_id] += weight_a / (k_rrf + rank)

        for rank_idx, doc in enumerate(run_b.get(qid, []), start=1):
            rank = doc.rank if doc.rank >= 1 else rank_idx
            scores[doc.doc_id] += weight_b / (k_rrf + rank)

        ranked_pairs = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]
        fused[qid] = [
            ScoredDoc(
                qid=qid,
                doc_id=doc_id,
                rank=rank,
                score=float(score),
                run_id=run_id,
            )
            for rank, (doc_id, score) in enumerate(ranked_pairs, start=1)
        ]

    return fused


def fuse_trec_files(
    run_a_path: Path,
    run_b_path: Path,
    out_path: Path,
    run_id: str,
    alpha: float = 0.5,
    k_rrf: int = 60,
    top_k: int = 1000,
) -> Path:
    """Read two existing `run.trec` files (fail-fast if missing) and write fused run."""
    if not run_a_path.is_file():
        raise FileNotFoundError(f"Missing run-a TREC file: {run_a_path}")
    if not run_b_path.is_file():
        raise FileNotFoundError(f"Missing run-b TREC file: {run_b_path}")

    run_a = read_trec_run(run_a_path)
    run_b = read_trec_run(run_b_path)
    fused = fuse_runs(
        run_a=run_a,
        run_b=run_b,
        run_id=run_id,
        alpha=alpha,
        k_rrf=k_rrf,
        top_k=top_k,
    )
    return write_trec_run(out_path, fused, run_id=run_id, top_k=top_k)
