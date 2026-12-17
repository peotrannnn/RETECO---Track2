"""CLI entry point for the RETECO Track 2 (RECOR) retrieval pipeline."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reteco.config import Settings, get_settings
from reteco.data_loader import load_corpus, load_turns, resolve_domains
from reteco.evaluation.analyzer import generate_analysis_report
from reteco.evaluation.cranfield import (
    evaluate_cranfield_run,
    run_cranfield_bm25,
    run_cranfield_dense,
    run_cranfield_fuse,
    run_cranfield_rerank,
)
from reteco.evaluation.eval_runner import (
    aggregate_run_summary,
    evaluate_domain_run,
    load_run_metadata,
    save_run_metadata,
)
from reteco.evaluation.trec_io import write_trec_run
from reteco.indexing.dense_indexer import DenseIndexer
from reteco.models import QueryMode, RunConfig
from reteco.query_processing.base import BaseQueryProcessor, load_or_build_queries
from reteco.query_processing.simple import get_simple_query_processor
from reteco.ranking.fusion import fuse_trec_files
from reteco.ranking.reranker import CrossEncoderReranker
from reteco.retrieval.dense import DenseRetriever


def _clear_memory() -> None:
    """Release RAM and GPU VRAM between domains."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _default_fuse_run_id(
    run_a: str, run_b: str, alpha: float, k_rrf: int
) -> str:
    """Construct canonical fusion run ID matching IDEA.md conventions."""
    for prefix in ("dev_", "train_"):
        if run_a.startswith(prefix) and run_b.startswith(prefix):
            sa = run_a[len(prefix) :]
            sb = run_b[len(prefix) :]
            return f"{prefix}fuse_{sa}_{sb}_a{alpha:g}_k{k_rrf}"
    return f"fuse_{run_a}_{run_b}_a{alpha:g}_k{k_rrf}"


def _infer_split_and_mode(
    run_id: str,
    split_arg: str | None,
    mode_arg: QueryMode | None,
    settings: Settings,
) -> tuple[str, QueryMode]:
    """Infer `(split, query_mode)` from `run_meta.json`, CLI flags, or `run_id`."""
    meta = load_run_metadata(run_id, settings=settings)
    split = split_arg or (meta.split if meta else None)
    if split is None:
        if run_id.startswith("train_"):
            split = "train"
        elif run_id.startswith("dev_"):
            split = "dev"
        else:
            split = "dev"

    mode = mode_arg or (
        meta.query_mode if meta and meta.query_mode in ("raw", "concat", "qr") else None  # type: ignore[assignment]
    )
    if mode is None:
        if "_qr" in run_id:
            mode = "qr"
        elif "_concat" in run_id or "_hist" in run_id:
            mode = "concat"
        else:
            mode = "raw"

    return split, mode


def _resolve_query_processor(
    query_mode: QueryMode,
    settings: Settings | None = None,
) -> BaseQueryProcessor | None:
    """Return built-in processor for `raw`/`concat`, or Member 1's rewriter for `qr`."""
    proc = get_simple_query_processor(query_mode)
    if proc is not None:
        return proc
    if query_mode == "qr":
        try:
            from reteco.query_processing import rewriter as qr_mod  # type: ignore[attr-defined]

            if hasattr(qr_mod, "LLMQueryRewriter"):
                return qr_mod.LLMQueryRewriter(settings=settings)
        except ImportError:
            pass
    return None


def _cmd_retrieve(args: argparse.Namespace, settings: Settings) -> int:
    domains = resolve_domains(args.domain)
    query_mode: QueryMode = args.query_mode
    split: str = args.split
    model: str = args.model
    run_id = args.run_id or f"{split}_{model}_{query_mode}"
    default_top_k = settings.bm25_top_k if model == "bm25" else settings.dense_top_k
    top_k: int = args.top_k if args.top_k is not None else default_top_k

    index_stats_by_domain: dict[str, Any] = {}
    processor = _resolve_query_processor(query_mode, settings=settings)

    for domain in domains:
        run_path = settings.domain_run_dir(run_id, domain) / "run.trec"
        if run_path.is_file() and not args.force:
            print(f"[cached] retrieve {run_id}/{domain}", flush=True)
        else:
            print(f"\n=== retrieve {run_id}/{domain} ===", flush=True)
            dom_dir = settings.track2_domain_dir(domain)
            turns = load_turns(domain=domain, split=split, settings=settings)
            queries = load_or_build_queries(
                domain=domain,
                split=split,
                query_mode=query_mode,
                turns=turns,
                processor=processor,
                settings=settings,
                force=args.force,
            )

            if model == "dense":
                corpus = load_corpus(dom_dir / "documents.jsonl", doc_key="doc_id")
                index_dir = settings.index_dir(domain, "dense")
                indexer = DenseIndexer(settings=settings)
                stats = indexer.build_index(
                    documents=corpus,
                    index_dir=index_dir,
                    domain=domain,
                    force=args.force,
                )
                index_stats_by_domain[domain] = stats.model_dump()
                del corpus

                q_embed_cache = (
                    settings.artifacts_dir
                    / "queries"
                    / domain
                    / f"{split}_{query_mode}_{settings.dense_model_name}.npy"
                )
                retriever = DenseRetriever(
                    index_dir=index_dir,
                    run_id=run_id,
                    settings=settings,
                    query_embed_cache_path=q_embed_cache,
                    force_query_embed=args.force,
                )
                try:
                    results = retriever.retrieve(queries, top_k=top_k)
                finally:
                    retriever.close()
                write_trec_run(run_path, results, run_id=run_id, top_k=top_k)
            elif model == "bm25":
                try:
                    from reteco.indexing import bm25_indexer  # type: ignore[attr-defined]
                    from reteco.retrieval import bm25 as bm25_ret  # type: ignore[attr-defined]
                except ImportError as exc:
                    raise NotImplementedError(
                        "BM25 pipeline modules (`indexing/bm25_indexer.py` & `retrieval/bm25.py`) "
                        "are owned by Member 1 and are not implemented yet."
                    ) from exc

                if not hasattr(bm25_ret, "BM25Retriever"):
                    raise NotImplementedError(
                        "BM25Retriever is not implemented yet in `retrieval/bm25.py`. "
                        "Run `official_baseline.py` or wait for Member 1's BM25 implementation."
                    )
                index_dir = settings.index_dir(domain, "bm25")
                if hasattr(bm25_indexer, "build_bm25_index"):
                    stats_bm25 = bm25_indexer.build_bm25_index(
                        domain=domain,
                        corpus_path=dom_dir / "documents.jsonl",
                        index_dir=index_dir,
                        force=args.force,
                        settings=settings,
                    )
                    index_stats_by_domain[domain] = stats_bm25.model_dump()
                retriever_bm25 = bm25_ret.BM25Retriever(
                    index_dir=index_dir,
                    run_id=run_id,
                    settings=settings,
                )
                try:
                    results = retriever_bm25.retrieve(queries, top_k=top_k)
                finally:
                    if hasattr(retriever_bm25, "close"):
                        retriever_bm25.close()
                write_trec_run(run_path, results, run_id=run_id, top_k=top_k)
            else:
                raise ValueError(f"Unsupported model: {model}")

        metrics_path = settings.domain_run_dir(run_id, domain) / "metrics.json"
        if not metrics_path.is_file() or args.force or not run_path.is_file():
            m = evaluate_domain_run(
                run_id=run_id, domain=domain, split=split, settings=settings
            )
            print(
                f"  {domain:<18} nDCG@10={m.get('NDCG@10', 0.0):.4f} "
                f"({m.get('num_topics', 0)} topics)",
                flush=True,
            )
        _clear_memory()

    model_versions = (
        {"dense": settings.dense_model_name}
        if model == "dense"
        else {"bm25": "lucene-pyserini"}
    )
    if query_mode == "qr":
        qr_model = (
            getattr(processor, "model_name", None) or settings.qr_model_name
        )
        model_versions["query_rewriter"] = qr_model

    qr_prompt_info: str | None = None
    if query_mode == "qr" and processor is not None:
        pv = getattr(processor, "prompt_version", None)
        pt = getattr(processor, "prompt_template", None)
        if pv and pt:
            qr_prompt_info = f"[{pv}]\n{pt}"
        elif pv or pt:
            qr_prompt_info = str(pv or pt)

    preprocessing_cfg: dict[str, Any] = {}
    if model == "bm25":
        preprocessing_cfg = {
            "analyzer": "lucene_english_porter_stopwords",
            "index_stats": index_stats_by_domain,
        }

    run_config = RunConfig(
        run_id=run_id,
        stage="retrieve",
        split=split,
        domains=domains,
        model_versions=model_versions,
        query_mode=query_mode,
        query_rewriting_prompt=qr_prompt_info,
        preprocessing=preprocessing_cfg,
        index_config=(
            {"dim": settings.dense_dim, "index_type": "faiss.IndexFlatIP"}
            if model == "dense"
            else {"k1": settings.bm25_k1, "b": settings.bm25_b}
        ),
        ranking_config={"top_k": top_k},
        random_seed=settings.random_seed,
        api_date=datetime.now(timezone.utc).date().isoformat()
        if (model == "dense" or query_mode == "qr")
        else None,
    )
    save_run_metadata(run_config, settings=settings)
    summary = aggregate_run_summary(
        run_id=run_id,
        domains=domains,
        split=split,
        run_config=run_config,
        settings=settings,
    )
    print(
        f"\n[summary] {run_id} ({split}, {len(summary['domains'])} domains) "
        f"Macro nDCG@10 = {summary['macro_average'].get('NDCG@10', 0.0):.4f}",
        flush=True,
    )
    return 0


def _prefer_richer_mode(mode_a: QueryMode, mode_b: QueryMode) -> QueryMode:
    """Select the higher-fidelity query representation when fusing two runs."""
    priority: dict[QueryMode, int] = {"raw": 0, "concat": 1, "qr": 2}
    return mode_a if priority[mode_a] >= priority[mode_b] else mode_b


def _cmd_fuse(args: argparse.Namespace, settings: Settings) -> int:
    domains = resolve_domains(args.domain)
    alpha: float = args.alpha if args.alpha is not None else settings.rrf_alpha
    k_rrf: int = args.k_rrf if args.k_rrf is not None else settings.rrf_k
    top_k: int = args.top_k if args.top_k is not None else settings.rrf_top_k
    run_id = args.run_id or _default_fuse_run_id(
        args.run_a, args.run_b, alpha, k_rrf
    )
    split, mode_a = _infer_split_and_mode(args.run_a, args.split, None, settings)
    _, mode_b = _infer_split_and_mode(args.run_b, args.split, None, settings)
    mode = _prefer_richer_mode(mode_a, mode_b)
    meta_a = load_run_metadata(args.run_a, settings=settings)
    meta_b = load_run_metadata(args.run_b, settings=settings)

    for domain in domains:
        run_a_path = settings.domain_run_dir(args.run_a, domain) / "run.trec"
        run_b_path = settings.domain_run_dir(args.run_b, domain) / "run.trec"
        out_path = settings.domain_run_dir(run_id, domain) / "run.trec"

        if not run_a_path.is_file():
            raise FileNotFoundError(
                f"Fail-fast: missing run-a TREC file at {run_a_path}"
            )
        if not run_b_path.is_file():
            raise FileNotFoundError(
                f"Fail-fast: missing run-b TREC file at {run_b_path}"
            )

        if out_path.is_file() and not args.force:
            print(f"[cached] fuse {run_id}/{domain}", flush=True)
        else:
            fuse_trec_files(
                run_a_path=run_a_path,
                run_b_path=run_b_path,
                out_path=out_path,
                run_id=run_id,
                alpha=alpha,
                k_rrf=k_rrf,
                top_k=top_k,
            )

        metrics_path = settings.domain_run_dir(run_id, domain) / "metrics.json"
        if not metrics_path.is_file() or args.force:
            m = evaluate_domain_run(
                run_id=run_id, domain=domain, split=split, settings=settings
            )
            print(
                f"  {domain:<18} nDCG@10={m.get('NDCG@10', 0.0):.4f}",
                flush=True,
            )
        _clear_memory()

    merged_models: dict[str, str] = {}
    if meta_a:
        merged_models.update(meta_a.model_versions)
    if meta_b:
        merged_models.update(meta_b.model_versions)

    run_config = RunConfig(
        run_id=run_id,
        stage="fuse",
        split=split,
        domains=domains,
        model_versions=merged_models,
        query_mode=mode,
        ranking_config={
            "run_a": args.run_a,
            "run_b": args.run_b,
            "alpha": alpha,
            "k_rrf": k_rrf,
            "top_k": top_k,
        },
        random_seed=settings.random_seed,
    )
    save_run_metadata(run_config, settings=settings)
    summary = aggregate_run_summary(
        run_id=run_id,
        domains=domains,
        split=split,
        run_config=run_config,
        settings=settings,
    )
    print(
        f"\n[summary] {run_id} Macro nDCG@10 = {summary['macro_average'].get('NDCG@10', 0.0):.4f}",
        flush=True,
    )
    return 0


def _cmd_rerank(args: argparse.Namespace, settings: Settings) -> int:
    domains = resolve_domains(args.domain)
    source_run = args.run
    top_k: int = args.top_k if args.top_k is not None else settings.rerank_top_k
    run_id = args.run_id or f"{source_run}_rerank{top_k}"
    split, query_mode = _infer_split_and_mode(
        source_run, args.split, args.query_mode, settings
    )
    source_meta = load_run_metadata(source_run, settings=settings)
    if args.query_mode is None and source_meta and source_meta.stage == "fuse":
        rc = source_meta.ranking_config or {}
        if rc.get("run_a") and rc.get("run_b"):
            _, ma = _infer_split_and_mode(str(rc["run_a"]), split, None, settings)
            _, mb = _infer_split_and_mode(str(rc["run_b"]), split, None, settings)
            query_mode = _prefer_richer_mode(ma, mb)
    reranker_model = args.reranker_model or settings.reranker_model_name
    api_url = args.api_url if args.api_url is not None else settings.rerank_api_url
    api_key = args.api_key if args.api_key is not None else settings.rerank_api_key
    batch_size = (
        args.batch_size if args.batch_size is not None else settings.rerank_batch_size
    )
    max_length = (
        args.max_length if args.max_length is not None else settings.rerank_max_length
    )
    dtype = args.dtype if args.dtype is not None else settings.rerank_dtype
    raw_instruct = (
        args.instruct if args.instruct is not None else settings.rerank_instruct
    )
    instruct = raw_instruct.strip() if raw_instruct and raw_instruct.strip() else None

    # Validate upstream files exist before loading CrossEncoder weights
    for domain in domains:
        in_path = settings.domain_run_dir(source_run, domain) / "run.trec"
        if not in_path.is_file():
            raise FileNotFoundError(
                f"Fail-fast: missing source run.trec at {in_path}"
            )

    reranker = CrossEncoderReranker(
        settings=settings,
        model_name=reranker_model,
        batch_size=batch_size,
        max_length=max_length,
        dtype=dtype,
        api_url=api_url,
        api_key=api_key,
        instruct=instruct,
    )
    processor = _resolve_query_processor(query_mode, settings=settings)

    try:
        for domain in domains:
            in_path = settings.domain_run_dir(source_run, domain) / "run.trec"
            out_path = settings.domain_run_dir(run_id, domain) / "run.trec"

            if out_path.is_file() and not args.force:
                print(f"[cached] rerank {run_id}/{domain}", flush=True)
            else:
                print(f"\n=== rerank {run_id}/{domain} ===", flush=True)
                turns = load_turns(domain=domain, split=split, settings=settings)
                queries = load_or_build_queries(
                    domain=domain,
                    split=split,
                    query_mode=query_mode,
                    turns=turns,
                    processor=processor,
                    settings=settings,
                    force=False,
                )
                queries_by_qid = {q.qid: q.text for q in queries}
                corpus_path = settings.track2_domain_dir(domain) / "documents.jsonl"
                reranker.rerank_trec_file(
                    in_run_path=in_path,
                    out_run_path=out_path,
                    queries_by_qid=queries_by_qid,
                    corpus_path=corpus_path,
                    run_id=run_id,
                    top_k=top_k,
                    doc_key="doc_id",
                )

            metrics_path = settings.domain_run_dir(run_id, domain) / "metrics.json"
            if not metrics_path.is_file() or args.force:
                m = evaluate_domain_run(
                    run_id=run_id, domain=domain, split=split, settings=settings
                )
                print(
                    f"  {domain:<18} nDCG@10={m.get('NDCG@10', 0.0):.4f}",
                    flush=True,
                )
            _clear_memory()
    finally:
        reranker.close()

    merged_models = dict(source_meta.model_versions) if source_meta else {}
    merged_models["reranker"] = reranker_model
    ranking_cfg = dict(source_meta.ranking_config) if source_meta else {}
    ranking_cfg.update(
        {
            "source_run": source_run,
            "rerank_top_k": top_k,
            "rerank_max_length": max_length,
            "rerank_backend": "remote_api" if api_url else "local_gpu",
            "rerank_instruct": instruct,
        }
    )

    run_config = RunConfig(
        run_id=run_id,
        stage="rerank",
        split=split,
        domains=domains,
        model_versions=merged_models,
        query_mode=query_mode,
        ranking_config=ranking_cfg,
        random_seed=settings.random_seed,
    )
    save_run_metadata(run_config, settings=settings)
    summary = aggregate_run_summary(
        run_id=run_id,
        domains=domains,
        split=split,
        run_config=run_config,
        settings=settings,
    )
    print(
        f"\n[summary] {run_id} Macro nDCG@10 = {summary['macro_average'].get('NDCG@10', 0.0):.4f}",
        flush=True,
    )
    return 0


def _cmd_eval(args: argparse.Namespace, settings: Settings) -> int:
    domains = resolve_domains(args.domain)
    run_id = args.run
    split, _ = _infer_split_and_mode(run_id, args.split, None, settings)

    for domain in domains:
        m = evaluate_domain_run(
            run_id=run_id, domain=domain, split=split, settings=settings
        )
        print(
            f"  {domain:<18} nDCG@10={m.get('NDCG@10', 0.0):.4f} "
            f"MAP@10={m.get('MAP@10', 0.0):.4f} Recall@10={m.get('Recall@10', 0.0):.4f} "
            f"MRR={m.get('MRR', 0.0):.4f}",
            flush=True,
        )

    summary = aggregate_run_summary(
        run_id=run_id,
        domains=domains,
        split=split,
        settings=settings,
    )
    print(json.dumps(summary["macro_average"], indent=2))
    return 0


def _cmd_analyze(args: argparse.Namespace, settings: Settings) -> int:
    run_ids = [r.strip() for r in args.runs.split(",") if r.strip()]
    if not run_ids:
        raise ValueError("`--runs` must list at least one run_id.")
    domains = resolve_domains(args.domain)
    out_dir = Path(args.out) if args.out else (settings.project_root / "reports" / "analysis")
    report = generate_analysis_report(
        run_ids=run_ids,
        out_dir=out_dir,
        baseline_run_id=args.baseline,
        target_run_id=args.target,
        domains=domains,
        split=args.split,
        top_n_cases=args.top_cases,
        top_k_docs=args.top_docs,
        settings=settings,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_cranfield(args: argparse.Namespace, settings: Settings) -> int:
    action = args.action
    if action == "retrieve":
        if args.model == "dense":
            run_id = args.run_id or f"cranfield_dense_{settings.dense_model_name}"
            metrics = run_cranfield_dense(
                run_id=run_id,
                top_k=args.top_k,
                score_threshold=args.score_threshold,
                positive_only=args.positive_only,
                force=args.force,
                settings=settings,
            )
        elif args.model == "bm25":
            run_id = args.run_id or "cranfield_bm25"
            metrics = run_cranfield_bm25(
                run_id=run_id,
                top_k=args.top_k,
                score_threshold=args.score_threshold,
                positive_only=args.positive_only,
                force=args.force,
                settings=settings,
            )
        else:
            raise ValueError(f"Unsupported cranfield retrieval model: {args.model}")
    elif action == "fuse":
        if not args.run_a or not args.run_b:
            raise ValueError("`cranfield fuse` requires --run-a and --run-b")
        metrics = run_cranfield_fuse(
            run_a=args.run_a,
            run_b=args.run_b,
            run_id=args.run_id,
            alpha=args.alpha if args.alpha is not None else settings.rrf_alpha,
            k_rrf=args.k_rrf if args.k_rrf is not None else settings.rrf_k,
            top_k=args.top_k,
            score_threshold=args.score_threshold,
            positive_only=args.positive_only,
            force=args.force,
            settings=settings,
        )
    elif action == "rerank":
        if not args.run:
            raise ValueError("`cranfield rerank` requires --run")
        metrics = run_cranfield_rerank(
            source_run_id=args.run,
            run_id=args.run_id,
            top_k=(
                args.rerank_top_k
                if args.rerank_top_k is not None
                else settings.rerank_top_k
            ),
            score_threshold=args.score_threshold,
            positive_only=args.positive_only,
            reranker_model=args.reranker_model,
            api_url=args.api_url,
            api_key=args.api_key,
            batch_size=args.batch_size,
            max_length=args.max_length,
            dtype=args.dtype,
            instruct=args.instruct,
            force=args.force,
            settings=settings,
        )
    elif action == "eval":
        if not args.run:
            raise ValueError("`cranfield eval` requires --run")
        metrics = evaluate_cranfield_run(
            run_id=args.run,
            score_threshold=args.score_threshold,
            positive_only=args.positive_only,
            settings=settings,
        )
    else:
        raise ValueError(f"Unsupported cranfield action: {action}")

    print(json.dumps(metrics, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build top-level CLI parser for RETECO Track 2."""
    parser = argparse.ArgumentParser(
        prog="reteco",
        description="RETECO SemEval 2027 Track 2 (RECOR) Retrieval Pipeline CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # retrieve
    p_ret = sub.add_parser("retrieve", help="Build index (if needed) and retrieve")
    p_ret.add_argument("--model", choices=["bm25", "dense"], required=True)
    p_ret.add_argument("--query-mode", choices=["raw", "concat", "qr"], required=True)
    p_ret.add_argument("--split", choices=["train", "dev"], default="dev")
    p_ret.add_argument("--domain", default="all")
    p_ret.add_argument("--run-id", default=None)
    p_ret.add_argument("--top-k", type=int, default=None)
    p_ret.add_argument("--force", action="store_true")

    # fuse
    p_fuse = sub.add_parser("fuse", help="Weighted RRF fusion of two existing runs")
    p_fuse.add_argument("--run-a", required=True)
    p_fuse.add_argument("--run-b", required=True)
    p_fuse.add_argument("--alpha", type=float, default=None)
    p_fuse.add_argument("--k-rrf", type=int, default=None)
    p_fuse.add_argument("--split", choices=["train", "dev"], default=None)
    p_fuse.add_argument("--domain", default="all")
    p_fuse.add_argument("--run-id", default=None)
    p_fuse.add_argument("--top-k", type=int, default=None)
    p_fuse.add_argument("--force", action="store_true")

    # rerank
    p_rerank = sub.add_parser("rerank", help="Cross-Encoder rerank Top-K of a run")
    p_rerank.add_argument("--run", required=True)
    p_rerank.add_argument("--top-k", type=int, default=None)
    p_rerank.add_argument("--reranker-model", default=None)
    p_rerank.add_argument("--api-url", default=None)
    p_rerank.add_argument("--api-key", default=None)
    p_rerank.add_argument("--batch-size", type=int, default=None)
    p_rerank.add_argument("--max-length", type=int, default=None)
    p_rerank.add_argument(
        "--dtype", choices=["auto", "float16", "bfloat16", "float32"], default=None
    )
    p_rerank.add_argument(
        "--instruct",
        "--rerank-instruct",
        dest="instruct",
        default=None,
        help="Optional Instruct string sent to instruction-aware rerankers (e.g. Qwen3-Reranker).",
    )
    p_rerank.add_argument("--split", choices=["train", "dev"], default=None)
    p_rerank.add_argument("--query-mode", choices=["raw", "concat", "qr"], default=None)
    p_rerank.add_argument("--domain", default="all")
    p_rerank.add_argument("--run-id", default=None)
    p_rerank.add_argument("--force", action="store_true")

    # eval
    p_eval = sub.add_parser("eval", help="Validate & score an existing run")
    p_eval.add_argument("--run", required=True)
    p_eval.add_argument("--split", choices=["train", "dev"], default=None)
    p_eval.add_argument("--domain", default="all")
    p_eval.add_argument("--force", action="store_true")

    # analyze
    p_ana = sub.add_parser(
        "analyze",
        help="Generate Table 1, Table 2 (domain x turn depth), and Error Analysis",
    )
    p_ana.add_argument(
        "--runs",
        required=True,
        help="Comma-separated run_ids in comparison order (e.g. dev_bm25_raw,dev_bm25_qr,dev_dense_qr)",
    )
    p_ana.add_argument("--baseline", default=None, help="Baseline run_id for Best/Worst delta")
    p_ana.add_argument("--target", default=None, help="Target run_id for Best/Worst delta")
    p_ana.add_argument("--split", choices=["train", "dev"], default=None)
    p_ana.add_argument("--domain", default="all")
    p_ana.add_argument("--top-cases", type=int, default=2)
    p_ana.add_argument("--top-docs", type=int, default=5)
    p_ana.add_argument("--out", default=None)

    # cranfield (isolated benchmark)
    p_cran = sub.add_parser(
        "cranfield", help="Run isolated evaluation on Cranfield (MAP, P, R, F1)"
    )
    p_cran.add_argument(
        "action", choices=["retrieve", "fuse", "rerank", "eval"]
    )
    p_cran.add_argument("--model", choices=["dense", "bm25"], default="dense")
    p_cran.add_argument("--run", default=None)
    p_cran.add_argument("--run-a", default=None)
    p_cran.add_argument("--run-b", default=None)
    p_cran.add_argument("--run-id", default=None)
    p_cran.add_argument("--alpha", type=float, default=None)
    p_cran.add_argument("--k-rrf", type=int, default=None)
    p_cran.add_argument("--top-k", type=int, default=None)
    p_cran.add_argument("--rerank-top-k", type=int, default=None)
    p_cran.add_argument("--reranker-model", default=None)
    p_cran.add_argument("--api-url", default=None)
    p_cran.add_argument("--api-key", default=None)
    p_cran.add_argument("--batch-size", type=int, default=None)
    p_cran.add_argument("--max-length", type=int, default=None)
    p_cran.add_argument(
        "--dtype", choices=["auto", "float16", "bfloat16", "float32"], default=None
    )
    p_cran.add_argument(
        "--instruct",
        "--rerank-instruct",
        dest="instruct",
        default=None,
        help="Optional Instruct string sent to instruction-aware rerankers (e.g. Qwen3-Reranker).",
    )
    p_cran.add_argument("--score-threshold", type=float, default=None)
    p_cran.add_argument("--positive-only", action="store_true")
    p_cran.add_argument("--force", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command == "retrieve":
        return _cmd_retrieve(args, settings)
    if args.command == "fuse":
        return _cmd_fuse(args, settings)
    if args.command == "rerank":
        return _cmd_rerank(args, settings)
    if args.command == "eval":
        return _cmd_eval(args, settings)
    if args.command == "analyze":
        return _cmd_analyze(args, settings)
    if args.command == "cranfield":
        return _cmd_cranfield(args, settings)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
