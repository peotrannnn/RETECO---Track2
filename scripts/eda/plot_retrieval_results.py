"""Generate retrieval evaluation figures for RETECO Track 2 (RECOR).

Reads verified metrics from:
- ``runs/<run_id>/summary.json``
- ``reports/analysis/analysis_summary.json``
- ``runs/train11_bm25_concat`` + ``runs/train11_dense_qr_v2`` (for exact RRF grid search)

Outputs 4 publication-ready PNG figures into ``reports/retrieval_results/figures/``:
1. ``fig1_dev_overall_comparison.png``
2. ``fig2_dev_per_domain_heatmap.png``
3. ``fig3_dev_turn_depth.png``
4. ``fig4_train11_rrf_gridsearch.png``
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_reteco")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytrec_eval

from reteco.config import DOMAINS, get_settings
from reteco.data_loader import load_corpus, load_qrels, restrict_qrels_to_corpus
from reteco.evaluation.trec_io import read_trec_run

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "runs"
ANALYSIS_JSON = ROOT / "reports" / "analysis" / "analysis_summary.json"
FIG_DIR = ROOT / "reports" / "retrieval_results" / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.9,
        "savefig.dpi": 200,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _load_summary(run_id: str) -> dict:
    path = RUNS_DIR / run_id / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing summary.json for {run_id}: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_fig1_overall(out_path: Path) -> None:
    runs = [
        ("dev_bm25_raw", "BM25\n(raw)"),
        ("dev_bm25_qr", "BM25\n(qr v1)"),
        ("dev_dense_concat", "Dense\n(concat)"),
        ("dev_bm25_concat", "BM25 (concat)\n[Baseline]"),
        ("dev_dense_qr", "Dense\n(qr v1)"),
        ("dev_dense_qr_v2", "Dense\n(qr v2)"),
        ("dev_fuse_bm25_concat_dense_qr_a0.5_k10", "Hybrid v1\n(a=0.5, k=10)"),
        ("dev_fuse_bm25_concat_dense_qr_v2_a0.35_k10", "Hybrid v2\n(a=0.35, k=10)"),
        ("dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10", "Hybrid v2\n(a=0.4, k=10)"),
    ]

    ndcg10, recall10, mrr = [], [], []
    labels = []
    for run_id, label in runs:
        m = _load_summary(run_id)["macro_average"]
        ndcg10.append(m["NDCG@10"])
        recall10.append(m["Recall@10"])
        mrr.append(m["MRR"])
        labels.append(label)

    baseline_ndcg = _load_summary("dev_bm25_concat")["macro_average"]["NDCG@10"]

    x = np.arange(len(runs))
    width = 0.26

    fig, ax = plt.subplots(figsize=(15.2, 6.2))
    b1 = ax.bar(x - width, ndcg10, width, label="Macro nDCG@10", color="#2563eb", zorder=3)
    b2 = ax.bar(x, recall10, width, label="Recall@10", color="#10b981", zorder=3)
    b3 = ax.bar(x + width, mrr, width, label="MRR", color="#f59e0b", zorder=3)

    ax.axhline(
        baseline_ndcg,
        color="#ef4444",
        linestyle="--",
        linewidth=1.5,
        label=f"Official Baseline nDCG@10 ({baseline_ndcg:.4f})",
        zorder=4,
    )

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3.5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#111111",
            )

    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(
        "RETECO Track 2 (Dev, 11 Domains, 858 Turns) — Retrieval Comparison (v1 vs. v2)",
        fontsize=13,
        pad=10,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylim(0.0, 0.83)
    ax.grid(axis="y", color="#e5e7eb", linestyle="-", linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=9.8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_per_domain_heatmap(out_path: Path, analysis: dict) -> None:
    cols = [
        ("dev_bm25_raw", "BM25 (raw)"),
        ("dev_bm25_concat", "BM25 (concat) [Base]"),
        ("dev_bm25_qr", "BM25 (qr v1)"),
        ("dev_dense_concat", "Dense (concat)"),
        ("dev_dense_qr", "Dense (qr v1)"),
        ("dev_dense_qr_v2", "Dense (qr v2)"),
        ("dev_fuse_bm25_concat_dense_qr_a0.4_k10", "Hybrid v1 (a=0.4)"),
        ("dev_fuse_bm25_concat_dense_qr_v2_a0.35_k10", "Hybrid v2 (a=0.35)"),
        ("dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10", "Hybrid v2 (a=0.4)"),
    ]

    rows = analysis["table2"]["per_domain"]
    domains = [r["domain"] for r in rows]
    mat = np.array([[r["scores"][rid] for rid, _ in cols] for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(13.6, 6.8))
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.10, vmax=0.70)

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([lbl for _, lbl in cols], rotation=22, ha="right", fontsize=9.5)
    ax.set_yticks(np.arange(len(domains)))
    ax.set_yticklabels(domains, fontsize=10)
    ax.set_title("Per-Domain nDCG@10 Across 11 RETECO Domains (Dev Split)", fontsize=13, pad=10)

    for i in range(mat.shape[0]):
        row_max = float(np.max(mat[i]))
        for j in range(mat.shape[1]):
            val = mat[i, j]
            is_max = abs(val - row_max) < 1e-6
            text_color = "white" if val >= 0.47 else "#111111"
            ax.text(
                j,
                i,
                f"{val:.3f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9.0,
                fontweight="bold" if is_max else "normal",
            )

    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.03)
    cbar.set_label("nDCG@10", fontsize=10.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_turn_depth(out_path: Path, analysis: dict) -> None:
    by_turn = analysis["table2"]["by_turn"]
    buckets = [row["turn_bucket"] for row in by_turn]
    x = np.arange(len(buckets))

    series = [
        ("dev_bm25_raw", "BM25 (raw)", "#94a3b8", "--", 1.7, "o"),
        ("dev_bm25_qr", "BM25 (qr v1)", "#f97316", ":", 1.8, "o"),
        ("dev_dense_concat", "Dense (concat)", "#a855f7", "-.", 1.8, "o"),
        ("dev_bm25_concat", "BM25 (concat) [Baseline]", "#ef4444", "--", 2.0, "o"),
        ("dev_dense_qr", "Dense (qr v1)", "#06b6d4", ":", 2.0, "o"),
        ("dev_dense_qr_v2", "Dense (qr v2)", "#0284c7", "-", 2.2, "s"),
        ("dev_fuse_bm25_concat_dense_qr_a0.4_k10", "Hybrid v1 (a=0.4, k=10)", "#64748b", "-.", 1.9, "o"),
        ("dev_fuse_bm25_concat_dense_qr_v2_a0.35_k10", "Hybrid v2 (a=0.35, k=10)", "#10b981", "-", 2.3, "o"),
        ("dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10", "Hybrid v2 (a=0.4, k=10)", "#1d4ed8", "-", 2.6, "D"),
    ]

    fig, ax = plt.subplots(figsize=(11.8, 6.2))
    for run_id, label, color, ls, lw, marker in series:
        y = [row["scores"][run_id] for row in by_turn]
        ax.plot(
            x,
            y,
            label=label,
            color=color,
            linestyle=ls,
            linewidth=lw,
            marker=marker,
            markersize=6.2,
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(buckets, fontsize=10.5)
    ax.set_xlabel("Conversation Turn Depth", fontsize=11)
    ax.set_ylabel("Macro nDCG@10", fontsize=11)
    ax.set_title("Retrieval Performance by Conversation Turn Depth (Dev, 11 Domains)", fontsize=13, pad=10)
    ax.set_ylim(0.08, 0.62)
    ax.grid(True, color="#e5e7eb", linestyle="-", linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=3,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#d1d5db",
        fontsize=9.0,
    )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def compute_train11_rrf_grid_v2(
    alphas: list[float],
    ks: list[int],
) -> np.ndarray:
    """Compute exact Macro nDCG@10 grid on train (11 domains) for BM25(concat) + Dense(qr_v2)."""
    settings = get_settings()
    bm25_dir = RUNS_DIR / "train11_bm25_concat"
    dense_dir = RUNS_DIR / "train11_dense_qr_v2"

    # Preload qrels (restricted to corpus) and runs for all 11 domains
    domain_data: dict[str, tuple[dict, dict, dict]] = {}
    for dom in DOMAINS:
        dom_dir = ROOT / "reteco_data" / "track2_recor" / dom
        corpus = load_corpus(dom_dir / "documents.jsonl")
        corpus_ids = {d.doc_id for d in corpus}
        qrels = restrict_qrels_to_corpus(
            load_qrels(dom_dir / "qrels_train.txt"),
            corpus_ids,
        )

        run_a = read_trec_run(bm25_dir / dom / "run.trec")
        run_b = read_trec_run(dense_dir / dom / "run.trec")
        domain_data[dom] = (qrels, run_a, run_b)

    mat = np.zeros((len(alphas), len(ks)), dtype=float)
    for j, k_rrf in enumerate(ks):
        # Precompute per-domain reciprocal rank maps for this k_rrf
        for i, alpha in enumerate(alphas):
            dom_scores = []
            for dom in DOMAINS:
                qrels, run_a, run_b = domain_data[dom]
                fused_run: dict[str, dict[str, float]] = {}
                all_qids = set(run_a.keys()) | set(run_b.keys())
                for qid in all_qids:
                    scores: dict[str, float] = defaultdict(float)
                    for rank_idx, doc in enumerate(run_a.get(qid, []), start=1):
                        scores[doc.doc_id] += alpha / (k_rrf + rank_idx)
                    for rank_idx, doc in enumerate(run_b.get(qid, []), start=1):
                        scores[doc.doc_id] += (1.0 - alpha) / (k_rrf + rank_idx)
                    top_items = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:1000]
                    fused_run[qid] = {did: float(sc) for did, sc in top_items}

                evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
                res = evaluator.evaluate(fused_run)
                dom_ndcg = float(np.mean([v["ndcg_cut_10"] for v in res.values()]))
                dom_scores.append(dom_ndcg)
            mat[i, j] = float(np.mean(dom_scores))
    return mat


def plot_fig4_rrf_grid(out_path: Path) -> dict:
    alphas = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    ks = [10, 20, 40, 60]
    mat = compute_train11_rrf_grid_v2(alphas, ks)

    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    im = ax.imshow(mat, cmap="viridis", aspect="auto")

    ax.set_xticks(np.arange(len(ks)))
    ax.set_xticklabels([f"k={k}" for k in ks], fontsize=10.5)
    ax.set_yticks(np.arange(len(alphas)))
    ax.set_yticklabels([f"alpha={a:g}" for a in alphas], fontsize=10.5)
    ax.set_title(
        "RRF Grid Search on Train (11 Domains, 2,113 Turns)\nBM25 (concat) + Dense (recor-qr-v2)",
        fontsize=12.5,
        pad=10,
    )

    vmax = float(np.max(mat))
    vmin = float(np.min(mat))
    mid = vmin + 0.55 * (vmax - vmin)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            is_best = abs(val - vmax) < 1e-6
            text_color = "#111111" if val >= mid else "white"
            ax.text(
                j,
                i,
                f"{val:.4f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9.8,
                fontweight="bold" if is_best else "normal",
            )

    cbar = fig.colorbar(im, ax=ax, pad=0.03)
    cbar.set_label("Macro nDCG@10 (Train, 11 Domains)", fontsize=10.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "alphas": alphas,
        "ks": ks,
        "matrix": [[round(float(v), 5) for v in row] for row in mat],
    }


def main() -> None:
    import sys

    skip_grid = "--skip-grid" in sys.argv
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with ANALYSIS_JSON.open("r", encoding="utf-8") as f:
        analysis = json.load(f)

    plot_fig1_overall(FIG_DIR / "fig1_dev_overall_comparison.png")
    print("Saved fig1_dev_overall_comparison.png")

    plot_fig2_per_domain_heatmap(FIG_DIR / "fig2_dev_per_domain_heatmap.png", analysis)
    print("Saved fig2_dev_per_domain_heatmap.png")

    plot_fig3_turn_depth(FIG_DIR / "fig3_dev_turn_depth.png", analysis)
    print("Saved fig3_dev_turn_depth.png")

    if not skip_grid:
        grid = plot_fig4_rrf_grid(FIG_DIR / "fig4_train11_rrf_gridsearch.png")
        print("Saved fig4_train11_rrf_gridsearch.png")
        print(json.dumps(grid, indent=2))


if __name__ == "__main__":
    main()
