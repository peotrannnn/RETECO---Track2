"""Evaluation runner wrapping official utilities (`format_checker.py`, `scorer.py`) and pytrec_eval."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytrec_eval

from reteco.config import DOMAINS, Settings, get_settings
from reteco.data_loader import load_corpus, load_qrels, restrict_qrels_to_corpus
from reteco.evaluation.trec_io import read_trec_run, trec_to_score_dict
from reteco.models import ExperimentRecord, RunConfig
from reteco.mornitoring import log_experiment


def calculate_retrieval_metrics(
    results: dict[str, dict[str, float]],
    qrels: dict[str, dict[str, int]],
    k_values: tuple[int, ...] = (1, 5, 10, 25, 50, 100),
) -> dict[str, Any]:
    """Compute official IR metrics via `pytrec_eval` matching `official_baseline.py`."""
    ndcg: dict[str, float] = {}
    _map: dict[str, float] = {}
    recall: dict[str, float] = {}
    precision: dict[str, float] = {}
    for k in k_values:
        ndcg[f"NDCG@{k}"] = 0.0
        _map[f"MAP@{k}"] = 0.0
        recall[f"Recall@{k}"] = 0.0
        precision[f"P@{k}"] = 0.0

    ks = ",".join(str(k) for k in k_values)
    evaluator = pytrec_eval.RelevanceEvaluator(
        qrels,
        {
            f"map_cut.{ks}",
            f"ndcg_cut.{ks}",
            f"recall.{ks}",
            f"P.{ks}",
            "recip_rank",
        },
    )
    scores = evaluator.evaluate(results)
    if not scores:
        return {}

    mrr_sum = 0.0
    for qid in scores:
        for k in k_values:
            ndcg[f"NDCG@{k}"] += scores[qid][f"ndcg_cut_{k}"]
            _map[f"MAP@{k}"] += scores[qid][f"map_cut_{k}"]
            recall[f"Recall@{k}"] += scores[qid][f"recall_{k}"]
            precision[f"P@{k}"] += scores[qid][f"P_{k}"]
        mrr_sum += scores[qid]["recip_rank"]

    n = len(scores)
    for k in k_values:
        ndcg[f"NDCG@{k}"] = round(ndcg[f"NDCG@{k}"] / n, 5)
        _map[f"MAP@{k}"] = round(_map[f"MAP@{k}"] / n, 5)
        recall[f"Recall@{k}"] = round(recall[f"Recall@{k}"] / n, 5)
        precision[f"P@{k}"] = round(precision[f"P@{k}"] / n, 5)

    return {
        **ndcg,
        **_map,
        **recall,
        **precision,
        "MRR": round(mrr_sum / n, 5),
        "num_topics": n,
    }


def validate_trec_file(
    run_path: Path,
    qrels_path: Path | None = None,
    corpus_path: Path | None = None,
    doc_key: str = "doc_id",
    settings: Settings | None = None,
) -> None:
    """Validate a TREC run file using `src/reteco/utilities/format_checker.py`."""
    cfg = settings or get_settings()
    checker_path = (
        cfg.project_root / "src" / "reteco" / "utilities" / "format_checker.py"
    )
    cmd = [sys.executable, str(checker_path), str(run_path)]
    if qrels_path is not None:
        cmd.extend(["--qrels", str(qrels_path)])
    if corpus_path is not None:
        cmd.extend(["--corpus", str(corpus_path), "--doc-key", doc_key])

    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"TREC format check failed for {run_path}:\n{proc.stdout}\n{proc.stderr}"
        )


def run_official_scorer(
    run_path: Path,
    qrels_path: Path,
    k: int = 10,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run `src/reteco/utilities/scorer.py --track 2 --json` and parse output."""
    cfg = settings or get_settings()
    scorer_path = cfg.project_root / "src" / "reteco" / "utilities" / "scorer.py"
    cmd = [
        sys.executable,
        str(scorer_path),
        "--track",
        "2",
        "--run",
        str(run_path),
        "--qrels",
        str(qrels_path),
        "--k",
        str(k),
        "--json",
    ]
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Official scorer failed for {run_path}:\n{proc.stdout}\n{proc.stderr}"
        )
    return json.loads(proc.stdout)


def evaluate_domain_run(
    run_id: str,
    domain: str,
    split: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Validate and score a single domain's `run.trec`, writing `metrics.json`."""
    cfg = settings or get_settings()
    dom_dir = cfg.track2_domain_dir(domain)
    corpus_path = dom_dir / "documents.jsonl"
    qrels_path = dom_dir / f"qrels_{split}.txt"
    run_path = cfg.domain_run_dir(run_id, domain) / "run.trec"

    if not run_path.is_file():
        raise FileNotFoundError(f"Run file not found: {run_path}")

    validate_trec_file(
        run_path=run_path,
        qrels_path=qrels_path,
        corpus_path=corpus_path,
        doc_key="doc_id",
        settings=cfg,
    )

    scorer_out = run_official_scorer(
        run_path=run_path,
        qrels_path=qrels_path,
        k=10,
        settings=cfg,
    )

    corpus_ids = {d.doc_id for d in load_corpus(corpus_path, doc_key="doc_id")}
    qrels = restrict_qrels_to_corpus(load_qrels(qrels_path), corpus_ids)
    run_scores = trec_to_score_dict(read_trec_run(run_path))
    run_scores = {q: v for q, v in run_scores.items() if q in qrels}

    trec_metrics = calculate_retrieval_metrics(
        run_scores, qrels, k_values=cfg.eval_k_values
    )

    metrics = {
        "domain": domain,
        "split": split,
        "run_id": run_id,
        **trec_metrics,
        "official_scorer_ndcg10": scorer_out.get("nDCG@10"),
        "by_turn": scorer_out.get("by_turn", {}),
    }

    metrics_path = cfg.domain_run_dir(run_id, domain) / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def save_run_metadata(run_config: RunConfig, settings: Settings | None = None) -> Path:
    """Persist `run_meta.json` inside `runs/<run_id>/` for downstream stages."""
    cfg = settings or get_settings()
    run_dir = cfg.run_dir(run_config.run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    meta_path = run_dir / "run_meta.json"
    meta_path.write_text(run_config.model_dump_json(indent=2), encoding="utf-8")
    return meta_path


def load_run_metadata(run_id: str, settings: Settings | None = None) -> RunConfig | None:
    """Load `run_meta.json` for `run_id` if present."""
    cfg = settings or get_settings()
    meta_path = cfg.run_dir(run_id) / "run_meta.json"
    if not meta_path.is_file():
        return None
    return RunConfig.model_validate_json(meta_path.read_text(encoding="utf-8"))


def aggregate_run_summary(
    run_id: str,
    domains: list[str],
    split: str,
    run_config: RunConfig | None = None,
    settings: Settings | None = None,
    write_log: bool = True,
) -> dict[str, Any]:
    """Aggregate per-domain `metrics.json` into `summary.json` and log experiment."""
    cfg = settings or get_settings()
    per_domain: dict[str, dict[str, Any]] = {}

    for domain in domains:
        metrics_path = cfg.domain_run_dir(run_id, domain) / "metrics.json"
        if metrics_path.is_file():
            per_domain[domain] = json.loads(metrics_path.read_text(encoding="utf-8"))

    if not per_domain:
        raise ValueError(f"No metrics.json found for run '{run_id}' in domains {domains}")

    # Macro-average across evaluated domains (unweighted mean of domain means)
    scalar_keys = [
        k
        for k, v in next(iter(per_domain.values())).items()
        if isinstance(v, (int, float)) and k != "num_topics"
    ]
    macro_avg: dict[str, Any] = {}
    for key in scalar_keys:
        vals = [m[key] for m in per_domain.values() if key in m and m[key] is not None]
        if vals:
            macro_avg[key] = round(sum(vals) / len(vals), 5)
    macro_avg["num_topics"] = sum(
        int(m.get("num_topics", 0)) for m in per_domain.values()
    )
    macro_avg["num_domains"] = len(per_domain)
    macro_avg["is_full_11_domains"] = set(per_domain.keys()) == set(DOMAINS)

    # Macro-average turn-depth buckets
    turn_buckets = ("T1", "T2", "T3", "T4", "T5+")
    macro_by_turn: dict[str, float] = {}
    for bucket in turn_buckets:
        b_vals = [
            m["by_turn"][bucket]
            for m in per_domain.values()
            if isinstance(m.get("by_turn"), dict) and bucket in m["by_turn"]
        ]
        if b_vals:
            macro_by_turn[bucket] = round(sum(b_vals) / len(b_vals), 5)
    macro_avg["by_turn"] = macro_by_turn

    summary = {
        "run_id": run_id,
        "split": split,
        "domains": list(per_domain.keys()),
        "macro_average": macro_avg,
        "per_domain": per_domain,
    }

    summary_path = cfg.run_dir(run_id) / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if write_log:
        rc = run_config or load_run_metadata(run_id, settings=cfg)
        record = ExperimentRecord(
            run_id=run_id,
            stage=rc.stage if rc else "eval",
            split=split,
            api_date=rc.api_date if rc else None,
            model_versions=rc.model_versions if rc else {},
            query_mode=rc.query_mode if rc else None,
            query_rewriting_prompt=rc.query_rewriting_prompt if rc else None,
            preprocessing=rc.preprocessing if rc else {},
            index_config=rc.index_config if rc else {},
            ranking_config=rc.ranking_config if rc else {},
            random_seed=rc.random_seed if rc else cfg.random_seed,
            macro_metrics=macro_avg,
            per_domain_ndcg10={
                dom: float(m.get("NDCG@10", 0.0)) for dom, m in per_domain.items()
            },
        )
        log_experiment(record, settings=cfg)

    return summary
