---
trigger: always_on
---

# Architecture & Coding Rules (`src/reteco/`)

## Module Responsibilities

Follow the layout defined in `IDEA.md` under `src/reteco/`:

- `config.py`: Centralize all configuration via `pydantic_settings.BaseSettings` and `@lru_cache def get_settings() -> Settings`. Store `DOMAINS` (the 11 Track 2 domains), directory paths (`reteco_data`, `artifacts`, `runs`, `logs`), `random_seed`, BM25 `(k1, b)`, RRF `(alpha, k_rrf)`, and reranker `top_k`.
- `models.py`: Define Pydantic v2 schemas (`Document`, `Turn`, `ScoredDoc`, `RunConfig`, etc.) for typed interfaces between modules.
- `data_loader.py`: Load per-domain `documents.jsonl` (`doc_id`, `content`), `benchmark_{train,dev}.json`, and `qrels_{train,dev}.txt`. Treat `conversation_history == "No previous conversation."` as empty history (matching `official_baseline.py`).
- `query_processing/`:
  - `base.py`: `BaseQueryProcessor` interface.
  - `simple.py`: `RawQueryProcessor` and `ConcatHistoryProcessor`.
  - `rewriter.py`: `LLMQueryRewriter` with JSONL disk caching under `artifacts/queries/<domain>/`.
- `indexing/`:
  - `bm25_indexer.py`: Build per-domain Lucene index and export corpus/term statistics (unique terms before/after filtering, retention %, sample terms) for the CS419 report.
  - `dense_indexer.py`: Batch-encode per-domain corpus via Voyage AI (`voyage-4-large`, `input_type="document"`) into L2-normalized FAISS `IndexFlatIP` (`faiss.index` + `doc_ids.json`), saving checkpoints per domain/batch.
- `retrieval/`:
  - `base.py`: `BaseRetriever` interface.
  - `bm25.py`: `BM25Retriever` querying cached Lucene index.
  - `dense.py`: `DenseRetriever` querying cached FAISS `IndexFlatIP`.
- `ranking/`:
  - `fusion.py`: Weighted RRF reading two existing `run.trec` files (fail fast if either is missing).
  - `reranker.py`: `CrossEncoderReranker` reranking Top-K candidates from an existing `run.trec` (fail fast if missing).
- `evaluation/`:
  - `trec_io.py`: Read/write 6-column TREC runs (`qid Q0 doc_id rank score run_id`).
  - `eval_runner.py`: Wrap `format_checker.py`, `scorer.py`, and `pytrec_eval` to produce per-domain `metrics.json`, macro `summary.json`, and `logs/experiments.jsonl` records.
  - `analyzer.py`: Generate per-domain breakdown, turn-depth breakdown (`T1..T5+`), and qualitative Best/Worst case comparisons across runs.
  - `cranfield.py`: Run isolated full-dataset evaluation on Cranfield (`MAP`, `P`, `R`, `F1` without `@k`, across all 1,400 docs) without mixing into `reteco_data/` or modifying `src/reteco/utilities/`.
- `mornitoring.py`: Structured JSONL logger writing experiment records to `logs/experiments.jsonl`. (Preserve filename `mornitoring.py` unless all imports are updated together.)
- `main.py`: CLI entry point supporting `retrieve`, `fuse`, `rerank`, `eval` with `--domain all|<domain>|<comma-separated domains>` (e.g., `drones,law,economics`) and `--force` cache override.

## Code Quality & Reuse

- Target Python `>=3.13` with explicit type hints and concise docstrings on public classes/functions.
- Do **not** modify `src/reteco/starter_kit/official_baseline.py` or `src/reteco/utilities/` (`scorer.py`, `format_checker.py`, `ir_metrics.py`) unless explicitly requested; wrap or reuse their functions instead of duplicating scoring or TREC validation logic.
- Follow a **cache-first** execution pattern: check for existing `artifacts/` and `runs/<run_id>/<domain>/run.trec` before recomputing, unless `--force` is passed.
- Explicitly release large objects (`gc.collect()`, `torch.cuda.empty_cache()` when using PyTorch) between domains when iterating over `all`.
