"""TREC 6-column run file reader and writer (`qid Q0 doc_id rank score run_id`)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from reteco.models import ScoredDoc


def write_trec_run(
    path: Path,
    results_by_qid: dict[str, list[ScoredDoc]] | dict[str, list[tuple[str, float]]],
    run_id: str,
    top_k: int | None = None,
) -> Path:
    """Write a validated 6-column TREC run file.

    Enforces:
    - Deterministic descending score order (tie-broken by `doc_id`).
    - Deduplicated `doc_id` per `qid` (keeping first/highest occurrence).
    - Positive 1-based unique integer `rank` per `qid`.
    - Non-increasing float `score` with `rank`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".trec.tmp")

    with tmp_path.open("w", encoding="utf-8") as fh:
        for qid, candidates in results_by_qid.items():
            pairs: list[tuple[str, float]] = []
            for item in candidates:
                if isinstance(item, ScoredDoc):
                    pairs.append((item.doc_id, float(item.score)))
                else:
                    pairs.append((str(item[0]), float(item[1])))

            pairs.sort(key=lambda x: (-x[1], x[0]))

            seen_docs: set[str] = set()
            deduped: list[tuple[str, float]] = []
            for doc_id, score in pairs:
                if doc_id in seen_docs:
                    continue
                seen_docs.add(doc_id)
                deduped.append((doc_id, score))
                if top_k is not None and len(deduped) >= top_k:
                    break

            for rank, (doc_id, score) in enumerate(deduped, start=1):
                fh.write(f"{qid}\tQ0\t{doc_id}\t{rank}\t{score:.10f}\t{run_id}\n")

    tmp_path.replace(path)
    return path


def read_trec_run(path: Path) -> dict[str, list[ScoredDoc]]:
    """Read a 6-column TREC run file into `{qid: [ScoredDoc, ...]}` sorted by rank."""
    if not path.is_file():
        raise FileNotFoundError(f"TREC run file not found: {path}")

    grouped: dict[str, list[ScoredDoc]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            cols = line.split()
            if len(cols) != 6:
                raise ValueError(
                    f"{path}:{lineno}: expected 6 TREC columns, got {len(cols)}"
                )
            qid, _q0, doc_id, rank_s, score_s, tag = cols
            grouped[qid].append(
                ScoredDoc(
                    qid=qid,
                    doc_id=doc_id,
                    rank=int(rank_s),
                    score=float(score_s),
                    run_id=tag,
                )
            )

    ordered: dict[str, list[ScoredDoc]] = {}
    for qid, rows in grouped.items():
        rows.sort(key=lambda r: (r.rank, -r.score, r.doc_id))
        seen: set[str] = set()
        unique_rows: list[ScoredDoc] = []
        for row in rows:
            if row.doc_id in seen:
                continue
            seen.add(row.doc_id)
            unique_rows.append(row)
        ordered[qid] = unique_rows
    return ordered


def trec_to_score_dict(run: dict[str, list[ScoredDoc]]) -> dict[str, dict[str, float]]:
    """Convert `{qid: [ScoredDoc]}` to `{qid: {doc_id: score}}` for `pytrec_eval`."""
    return {
        qid: {doc.doc_id: doc.score for doc in docs}
        for qid, docs in run.items()
    }
