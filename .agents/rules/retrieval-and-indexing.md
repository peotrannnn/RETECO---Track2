---
trigger: model_decision
description: Apply when implementing or modifying query processing (raw, concat, LLM query rewriting), BM25 or dense indexing, retrieval, RRF fusion, or cross-encoder reranking.
---

# Retrieval, Indexing & Query Processing Rules

## 1. Query Context Modes (`query_processing/`)

Support and cache three standardized query representations per domain and split (`artifacts/queries/<domain>/{train,dev}_{raw,concat,qr}.jsonl`):

- `raw`: Current turn `query` only (must match `official_baseline.py :: topics_2a`).
- `concat`: Current turn `query` + `conversation_history`; omit history when `conversation_history == "No previous conversation."` (must match `topics_2a_hist` formatting).
- `qr` (Query Rewriting): Use Google AI Studio **Gemma 4** to rewrite `(H_{<t}, q_t) -> q'_t` into a self-contained query resolving coreferences and ellipses while preserving and expanding domain-specific technical terminology (bridging colloquial queries to technical passages).
  - Always cache rewritten queries to disk before retrieval.
  - Record the exact prompt template, LLM model version, temperature/seed, and API call date for reproducibility.

## 2. Indexing (`indexing/`)

Always build **11 independent per-domain indexes** under `artifacts/indexes/<domain>/` (using `--domain drones,law,economics` on `--split train` during iterative development, stress-testing `earth_science` before full `--domain all` runs):

- **Lexical (`bm25_lucene/`)**:
  - Use Lucene English Analyzer via `pyserini` (matching `official_baseline.py` tokenization/stemming/stopword pipeline) and Lucene BM25 (`k1=0.9`, `b=0.4` as official baseline; tunable on `train`).
  - Export per-domain term statistics required by `TODO.md` Section 2: `doc_count`, `unique_terms_before`, `unique_terms_after`, `retention_pct`, and 10–15 representative domain terms, plus indexing wall-clock time and disk size.
- **Dense (`dense_voyage-4-large/` or `dense_<model_name>/`)**:
  - Encode `documents.jsonl` in batches using **Voyage AI `voyage-4-large`** (`32k` context, `dim=1024`) with document input mode (`input_type="document"` when indexing corpus; `input_type="query"` when embedding queries), apply L2 normalization (`faiss.normalize_L2`), and index with `faiss.IndexFlatIP(dim)` so inner product equals cosine similarity.
  - Save `faiss.index` alongside `doc_ids.json` preserving exact row-to-`doc_id` alignment, writing checkpoints per domain/batch so corpus documents are only encoded once.
  - **Do not apply Parent-Child chunking or corpus-wide LLM Contextual Retrieval** to RETECO `documents.jsonl` (median doc length is `20` words, `p95=271` words; preserve original `doc_id` units).
  - **Do not replace `IndexFlatIP` with approximate indexes (e.g., HNSW)** unless memory prevents exact search: per-domain corpora (~46k docs on average) fit in RAM and `IndexFlatIP` guarantees 0% recall loss for fair benchmarking.

## 3. Retrieval, Fusion & Reranking (`retrieval/`, `ranking/`)

- **Retrieval**: Output top-1000 (or top-100 for final TREC submission parity) candidates per `qid` in descending score order with unique 1-based ranks.
- **Weighted RRF (`fusion.py`)**:
  - Compute $\text{score}_{\text{RRF}}(d, q) = \sum_{m \in \{A, B\}} \frac{w_m}{k_{\text{RRF}} + \text{rank}_m(d)}$ from two existing `run.trec` files using 1-based ranks.
  - Support weight ratio $\alpha$ (`w_A = \alpha`, `w_B = 1 - \alpha` or explicit weights) and $k_{\text{RRF}}$ (default `60`), tuned strictly on `train`.
- **Cross-Encoder Reranking (`reranker.py`)**:
  - Take Top-$K$ candidates (e.g., `top_k = 50` or `100`) from an existing `run.trec`, score `[CLS] query [SEP] doc [SEP]` pairs via Cross-Encoder, and re-sort deterministically.
  - Enforce that every `qid` in the input run retains valid, non-duplicate `document_id` entries and non-increasing scores.
