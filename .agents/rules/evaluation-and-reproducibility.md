---
trigger: model_decision
description: Apply when scoring runs, validating TREC files, computing domain or turn-depth breakdowns, running error analysis, or logging experiment metadata.
---

# Evaluation, Format Validation & Reproducibility Rules

## 1. Ground Truth & Topic IDs

- Track 2 Topic ID format is strictly `<conversation_id>_turn_<turn_id>` (e.g., `ex_3025_turn_1`).
- When scoring offline against `benchmark_{train,dev}.json` or `qrels_{train,dev}.txt`, restrict gold document IDs to documents present in that domain's `documents.jsonl` (`restrict_to_corpus`), matching `official_baseline.py`.
- Never evaluate or tune prompts/hyperparameters on `--split dev` during development; reserve `--split dev` for final benchmark reporting.

## 2. TREC Run Format & Validation

- Write run files to `runs/<run_id>/<domain>/run.trec` with 6 whitespace/tab-separated columns:
  `query_id Q0 document_id rank score run_id`
- Enforce:
  - Positive integer, unique 1-based `rank` per `query_id`.
  - Non-increasing float `score` with `rank`.
  - No duplicate `document_id` within the same `query_id`.
  - No missing target turns from the split's `qrels`.
- Validate every generated `run.trec` using `src/reteco/utilities/format_checker.py`:
  `uv run python src/reteco/utilities/format_checker.py <run.trec> --qrels <qrels.txt> --corpus <documents.jsonl> --doc-key doc_id`

## 3. Metrics & Diagnostic Reporting (`evaluation/`)

- **Official Ranking Metric**: Turn-level `nDCG@10` aggregated as **Macro-average across all 11 domains** (average across turns within each domain first, then unweighted average of the 11 domain means). Never combine retrieval and generation scores.
- **Secondary Metrics**: Compute `MAP@10`, `Recall@10`, `MRR`, and `P@10` via `pytrec_eval` (matching `K_VALUES = [1, 5, 10, 25, 50, 100]` in `official_baseline.py`).
- **Required CS419 Diagnostics (`analyzer.py`)**:
  1. Per-domain `nDCG@10` table across all 11 domains (`summary.json`).
  2. Turn-depth `nDCG@10` breakdown by buckets `T1`, `T2`, `T3`, `T4`, `T5+` (using the `turn_bucket` convention in `src/reteco/utilities/scorer.py`).
  3. Error analysis helper extracting **Best Cases** and **Worst Cases** with side-by-side Top-3/Top-5 retrieved documents across BM25, Dense, and Hybrid for identical `qid`s.

## 4. Reproducibility Logging (`mornitoring.py` -> `logs/experiments.jsonl`)

Every experiment run MUST append a structured JSON record containing:

- `run_id`, `split`, `timestamp` / `api_date`
- `model_versions` (embedding model, LLM query rewriter, cross-encoder reranker)
- `query_mode` (`raw`, `concat`, `qr`) and `query_rewriting_prompt` (exact string or versioned prompt ID)
- `preprocessing` (analyzer/tokenizer settings)
- `index_config` (`k1`, `b`, `embedding_dim`, `index_type`, `index_time_sec`, `index_size_bytes`)
- `ranking_config` (`alpha`, `k_rrf`, `rerank_top_k`)
- `random_seed`
- `macro_metrics` and per-domain `nDCG@10`
