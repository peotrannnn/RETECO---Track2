# AGENTS.md — RETECO SemEval 2027 (Track 2: RECOR)

Project-level instructions for AI coding agents working in this repository.
Detailed domain rules live in `.agents/rules/`.

## Project Context

- **Task**: SemEval 2027 RETECO — **Track 2 (RECOR: Reasoning-Intensive Conversational Retrieval)**, specifically **CS419 Sub-track 2a** (Conversational Retrieval). Sub-tracks 2b and 2c generation/LLM-judge pipelines are not implemented in this repo.
- **Scale**: 11 English domains (`biology`, `drones`, `earth_science`, `economics`, `hardware`, `law`, `medicalsciences`, `politics`, `psychology`, `robotics`, `sustainable_living`) totaling **507,141 documents**, **707 conversations** (`496` train / `211` dev), and **2,971 target turns** (`2,113` train / `858` dev).
- **Approaches Compared**:
   1. Probabilistic Lexical: Lucene BM25 (`pyserini` / Apache Lucene inverted index).
  2. Dense Semantic: Gemini Embedding + FAISS `IndexFlatIP` (exact cosine search via L2 normalization).
  3. Hybrid & Two-Stage: Weighted RRF fusion (BM25 + Dense) + Cross-Encoder Reranker (`Sentence-Transformers` / `PyTorch`).
  4. Query Context Strategies: `raw` (current turn), `concat` (history + current turn), `qr` (LLM Query Rewriting).

## Environment & Tech Stack

- **Python**: `>=3.13` managed with `uv` (`uv sync`, `uv run ...`). See `pyproject.toml`.
- **Official Baseline Dependencies**: `pyserini>=2.4` (requires JDK 21 with `JAVA_HOME` and `JVM_PATH`), `gensim>=4.4`, `pytrec-eval-terrier>=0.5.11`.
- **Planned Pipeline Dependencies**: `pydantic-settings`, `pydantic`, `faiss`, Gemini API SDK, `sentence-transformers` / `torch`.

## Repository Map

- `TASK.md`, `TODO.md`, `IDEA.md`: Authoritative task specification, CS419 deliverables checklist, and architecture plan.
- `reteco_data/track2_recor/<domain>/`: Official corpus (`documents.jsonl`), conversations (`benchmark_{train,dev}.json`), relevance labels (`qrels_{train,dev}.txt`), and `reteco_data/split_manifest.json` (`seed: 20270101`).
- `src/reteco/starter_kit/official_baseline.py`: Working official BM25 baseline (`k1=0.9, b=0.4`) + `pytrec_eval`. **Keep intact as reference parity.**
- `src/reteco/utilities/`: Working pure-Python evaluation tools (`scorer.py`, `format_checker.py`, `ir_metrics.py`). **Reuse rather than duplicating.**
- `src/reteco/`: CS419 modular pipeline (`main.py`, `config.py`, `models.py`, `data_loader.py`, `mornitoring.py`, `query_processing/`, `indexing/`, `retrieval/`, `ranking/`, `evaluation/`). Currently mostly stubbed; implement according to `IDEA.md`.

## Non-Negotiable Constraints

1. **Corpus & Split Integrity**:
   - Never add, replace, or augment retrieval documents with external corpora.
   - Tune prompts and hyperparameters (`k1`, `b`, `alpha`, `k_rrf`, `top_k`) strictly on `--split train`. Report final numbers on `--split dev`.
   - Filter gold judgments against corpus document IDs (`restrict_to_corpus`), as 3 upstream gold IDs are absent from the release corpora (`split_manifest.json`).
2. **Per-Domain Isolation**:
   - Build separate indexes and run retrieval independently per domain (11 domains), releasing RAM/GPU memory between domains.
3. **Official Evaluation & TREC Format**:
   - Official ranking metric: **Macro-average `nDCG@10`** across all 11 domains (mean turn-level `nDCG@10` per domain, then unweighted mean over 11 domains).
   - Run files must follow 6-column TREC format (`query_id Q0 document_id rank score run_id`) with `query_id = <conversation_id>_turn_<turn_id>`, no duplicate `document_id` per query, no missing turns, and must pass `src/reteco/utilities/format_checker.py`.
4. **Reproducibility & Cache-First Design**:
   - Log `model_versions`, `query_rewriting_prompt`, `preprocessing`, `index_config`, `random_seed`, and `API_dates` for every run in `logs/experiments.jsonl`.
   - CLI stages (`retrieve`, `fuse`, `rerank`, `eval`) must skip work when cached artifacts/runs exist unless `--force` is passed, and fail fast if required upstream runs are missing.
