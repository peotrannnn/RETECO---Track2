"""Standalone multi-GPU offline reranker runner for Kaggle 2x T4 / remote GPUs (Way B).

Designed to run directly on Kaggle (Python 3.10+) without needing `pyserini`, JDK 21,
`faiss`, or `pytrec-eval`. Produces exact 6-column TREC `run.trec` files matching
`reteco.evaluation.trec_io` so you can copy `runs/<out_run>` back to local and run
`uv run reteco eval --run <out_run> --domain all`.

Example on Kaggle:
    pip install -q -U "sentence-transformers>=5.4.0" "transformers>=4.51.0" accelerate
    python scripts/kaggle_rerank_offline.py \\
        --data-root /kaggle/working/bundle \\
        --run dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10 \\
        --reranker-model Qwen/Qwen3-Reranker-0.6B \\
        --split dev --query-mode qr --domain all --top-k 100 \\
        --archive-out /kaggle/working/rerank_output.tar.gz
"""

from __future__ import annotations

import argparse
import gc
import json
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from sentence_transformers import CrossEncoder
from tqdm import tqdm

DOMAINS: tuple[str, ...] = (
    "biology",
    "drones",
    "earth_science",
    "economics",
    "hardware",
    "law",
    "medicalsciences",
    "politics",
    "psychology",
    "robotics",
    "sustainable_living",
)


def resolve_domains(domain_arg: str) -> list[str]:
    cleaned = domain_arg.strip()
    if cleaned == "all":
        return list(DOMAINS)
    selected = [d.strip() for d in cleaned.split(",") if d.strip()]
    unknown = [d for d in selected if d not in DOMAINS]
    if unknown:
        raise ValueError(f"Unknown domain(s): {unknown}. Valid: {DOMAINS}")
    return selected


def resolve_torch_dtype(dtype_spec: str) -> torch.dtype:
    normalized = (dtype_spec or "auto").strip().lower()
    explicit = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if normalized in explicit:
        return explicit[normalized]
    if not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def read_trec_run(path: Path) -> dict[str, list[tuple[str, int, float]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input run.trec not found: {path}")
    grouped: dict[str, list[tuple[str, int, float]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            cols = line.split()
            if len(cols) != 6:
                raise ValueError(f"{path}:{lineno}: expected 6 TREC columns, got {len(cols)}")
            qid, _q0, doc_id, rank_s, score_s, _tag = cols
            grouped[qid].append((doc_id, int(rank_s), float(score_s)))

    ordered: dict[str, list[tuple[str, int, float]]] = {}
    for qid, rows in grouped.items():
        rows.sort(key=lambda r: (r[1], -r[2], r[0]))
        seen: set[str] = set()
        unique_rows: list[tuple[str, int, float]] = []
        for row in rows:
            if row[0] in seen:
                continue
            seen.add(row[0])
            unique_rows.append(row)
        ordered[qid] = unique_rows
    return ordered


def write_trec_run(
    path: Path,
    results_by_qid: dict[str, list[tuple[str, float]]],
    run_id: str,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".trec.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for qid, pairs in results_by_qid.items():
            sorted_pairs = sorted(pairs, key=lambda x: (-x[1], x[0]))
            seen: set[str] = set()
            rank = 0
            for doc_id, score in sorted_pairs:
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                rank += 1
                fh.write(f"{qid}\tQ0\t{doc_id}\t{rank}\t{score:.10f}\t{run_id}\n")
    tmp_path.replace(path)
    return path


def load_corpus_subset(
    corpus_path: Path,
    needed_doc_ids: set[str],
    doc_key: str = "doc_id",
) -> dict[str, str]:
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


def load_query_map(cache_path: Path) -> dict[str, str]:
    if not cache_path.is_file():
        raise FileNotFoundError(f"Query cache not found: {cache_path}")
    queries: dict[str, str] = {}
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = str(row.get("qid") or row.get("query_id"))
            text = (
                row.get("text")
                or row.get("rewritten_query")
                or row.get("query")
                or ""
            )
            queries[qid] = str(text)
    return queries


def rerank_one_file(
    in_run_path: Path,
    out_run_path: Path,
    queries_by_qid: dict[str, str],
    corpus_path: Path,
    out_run_id: str,
    top_k: int,
    score_fn: Any,
    chunk_size: int,
) -> float:
    t0 = time.perf_counter()
    run_results = read_trec_run(in_run_path)
    needed_doc_ids = {
        cand[0] for candidates in run_results.values() for cand in candidates[:top_k]
    }
    docs_by_id = load_corpus_subset(corpus_path, needed_doc_ids=needed_doc_ids)

    flat_pairs: list[tuple[str, str]] = []
    spans: list[tuple[str, int, int, list[tuple[str, int, float]], list[tuple[str, int, float]]]] = []
    for qid, candidates in run_results.items():
        if qid not in queries_by_qid:
            raise KeyError(f"Missing query text for qid '{qid}'")
        q_text = queries_by_qid[qid]
        head = candidates[:top_k]
        tail = candidates[top_k:]
        start = len(flat_pairs)
        for doc_id, _rank, _score in head:
            doc_text = docs_by_id.get(doc_id)
            if doc_text is None:
                raise KeyError(f"Missing doc '{doc_id}' in {corpus_path}")
            flat_pairs.append((q_text, doc_text))
        end = len(flat_pairs)
        spans.append((qid, start, end, head, tail))

    all_scores: list[float] = []
    for start in tqdm(
        range(0, len(flat_pairs), chunk_size),
        desc=f"  {in_run_path.parent.name}",
        unit="chunk",
        leave=False,
    ):
        all_scores.extend(score_fn(flat_pairs[start : start + chunk_size]))

    reranked: dict[str, list[tuple[str, float]]] = {}
    for qid, start, end, head, tail in spans:
        head_scores = all_scores[start:end]
        scored_head = [(cand[0], float(s)) for cand, s in zip(head, head_scores)]
        scored_head.sort(key=lambda x: (-x[1], x[0]))

        combined = list(scored_head)
        if tail:
            min_head = min((s for _, s in scored_head), default=0.0)
            seen = {doc_id for doc_id, _ in scored_head}
            offset = 0
            for doc_id, _rank, _score in tail:
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                offset += 1
                combined.append((doc_id, min_head - 1.0 - offset * 1e-4))
        reranked[qid] = combined

    write_trec_run(out_run_path, reranked, run_id=out_run_id)
    return round(time.perf_counter() - t0, 2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone multi-GPU offline reranker for Kaggle (Way B)."
    )
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--run", required=True, help="Source run_id")
    parser.add_argument("--out-run", default=None, help="Output run_id (default: <run>_rerank<top_k>)")
    parser.add_argument("--reranker-model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--split", choices=["train", "dev"], default="dev")
    parser.add_argument("--query-mode", choices=["raw", "concat", "qr"], default="qr")
    parser.add_argument("--domain", default="all")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument(
        "--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto"
    )
    parser.add_argument("--no-multi-gpu", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--instruct",
        default=None,
        help="Optional Instruct string for instruction-aware rerankers (e.g. Qwen3-Reranker).",
    )
    parser.add_argument("--cranfield", action="store_true", help="Rerank Cranfield instead of RETECO domains")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--archive-out", type=Path, default=None, help="Optional .tar.gz output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root: Path = args.data_root
    runs_root: Path = args.out_dir or (data_root / "runs")
    out_run_id: str = args.out_run or f"{args.run}_rerank{args.top_k}"

    cuda_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    use_multi = (not args.no_multi_gpu) and cuda_count > 1
    resolved_dtype = resolve_torch_dtype(args.dtype)

    model_kwargs: dict[str, Any] = {"dtype": resolved_dtype}
    if resolved_dtype in (torch.float16, torch.bfloat16) and cuda_count > 0:
        model_kwargs["attn_implementation"] = "sdpa"

    init_device = "cpu" if use_multi else ("cuda:0" if cuda_count > 0 else "cpu")
    print(
        f"[offline] Loading '{args.reranker_model}' (dtype={resolved_dtype}, "
        f"cuda_count={cuda_count}, multi_gpu={use_multi}, max_length={args.max_length})",
        flush=True,
    )
    model = CrossEncoder(
        args.reranker_model,
        max_length=args.max_length,
        device=init_device,
        trust_remote_code=args.trust_remote_code,
        model_kwargs=model_kwargs,
    )
    pool = None
    if use_multi:
        devices = [f"cuda:{i}" for i in range(cuda_count)]
        pool = model.start_multi_process_pool(target_devices=devices)
        print(f"[offline] Multi-GPU pool active on {devices}", flush=True)

    chunk_size = max(args.batch_size * 16, 512) if use_multi else max(args.batch_size * 8, 256)

    effective_instruct = args.instruct.strip() if args.instruct and args.instruct.strip() else None

    def _score(pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        predict_kwargs: dict[str, Any] = {
            "batch_size": args.batch_size,
            "show_progress_bar": False,
            "convert_to_numpy": True,
        }
        if pool is not None:
            predict_kwargs["pool"] = pool
            predict_kwargs["chunk_size"] = max(args.batch_size * 4, 128)
        if effective_instruct is not None:
            predict_kwargs["prompt"] = effective_instruct
        with torch.inference_mode():
            preds = model.predict(pairs, **predict_kwargs)
        return [float(x) for x in preds]

    timings: dict[str, float] = {}
    try:
        if args.cranfield:
            in_path = data_root / "runs" / "cranfield" / args.run / "run.trec"
            out_dir = runs_root / "cranfield" / out_run_id
            out_path = out_dir / "run.trec"
            if out_path.is_file() and not args.force:
                print(f"[cached] cranfield/{out_run_id}", flush=True)
            else:
                queries = load_query_map(data_root / "cranfield_data" / "queries.jsonl")
                corpus_path = data_root / "cranfield_data" / "documents.jsonl"
                sec = rerank_one_file(
                    in_run_path=in_path,
                    out_run_path=out_path,
                    queries_by_qid=queries,
                    corpus_path=corpus_path,
                    out_run_id=out_run_id,
                    top_k=args.top_k,
                    score_fn=_score,
                    chunk_size=chunk_size,
                )
                timings["cranfield"] = sec
                print(f"[done] cranfield/{out_run_id} ({sec:.1f}s)", flush=True)
        else:
            domains = resolve_domains(args.domain)
            for domain in domains:
                in_path = data_root / "runs" / args.run / domain / "run.trec"
                out_path = runs_root / out_run_id / domain / "run.trec"
                if out_path.is_file() and not args.force:
                    print(f"[cached] {out_run_id}/{domain}", flush=True)
                    continue
                q_path = (
                    data_root
                    / "artifacts"
                    / "queries"
                    / domain
                    / f"{args.split}_{args.query_mode}.jsonl"
                )
                corpus_path = (
                    data_root / "reteco_data" / "track2_recor" / domain / "documents.jsonl"
                )
                queries = load_query_map(q_path)
                sec = rerank_one_file(
                    in_run_path=in_path,
                    out_run_path=out_path,
                    queries_by_qid=queries,
                    corpus_path=corpus_path,
                    out_run_id=out_run_id,
                    top_k=args.top_k,
                    score_fn=_score,
                    chunk_size=chunk_size,
                )
                timings[domain] = sec
                print(f"[done] {out_run_id}/{domain} ({sec:.1f}s)", flush=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        meta_root = (runs_root / "cranfield" / out_run_id) if args.cranfield else (runs_root / out_run_id)
        meta_root.mkdir(parents=True, exist_ok=True)
        (meta_root / "kaggle_rerank_meta.json").write_text(
            json.dumps(
                {
                    "source_run": args.run,
                    "out_run": out_run_id,
                    "reranker_model": args.reranker_model,
                    "split": "cranfield" if args.cranfield else args.split,
                    "query_mode": args.query_mode,
                    "top_k": args.top_k,
                    "batch_size": args.batch_size,
                    "max_length": args.max_length,
                    "dtype": str(resolved_dtype),
                    "multi_gpu": use_multi,
                    "instruct": effective_instruct,
                    "timings_sec": timings,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        if args.archive_out is not None:
            args.archive_out.parent.mkdir(parents=True, exist_ok=True)
            arc_base = Path("runs") / "cranfield" / out_run_id if args.cranfield else Path("runs") / out_run_id
            with tarfile.open(args.archive_out, "w:gz") as tar:
                tar.add(meta_root, arcname=str(arc_base))
            print(f"[archive] Saved {args.archive_out}", flush=True)
    finally:
        if pool is not None:
            model.stop_multi_process_pool(pool)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
