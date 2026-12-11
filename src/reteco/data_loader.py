"""Dataset loaders for RETECO Track 2 (RECOR) and isolated Cranfield benchmark."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from reteco.config import DOMAINS, REPRESENTATIVE_DOMAINS, Settings, get_settings
from reteco.models import Document, Turn


def resolve_domains(domain_arg: str) -> list[str]:
    """Parse `--domain` CLI flag (`all`, single domain, or comma-separated list)."""
    raw = domain_arg.strip().lower()
    if raw == "all":
        return list(DOMAINS)
    if raw in ("rep", "representative"):
        return list(REPRESENTATIVE_DOMAINS)
    selected = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [d for d in selected if d not in DOMAINS]
    if unknown:
        raise ValueError(
            f"Unknown domain(s): {unknown}. Valid domains: {list(DOMAINS)}"
        )
    if not selected:
        raise ValueError("No valid domain specified.")
    return selected


def load_corpus(corpus_path: Path, doc_key: str = "doc_id") -> list[Document]:
    """Load `documents.jsonl` preserving exact corpus document order."""
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")
    docs: list[Document] = []
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            docs.append(Document(doc_id=str(row[doc_key]), content=row["content"]))
    return docs


def load_corpus_map(corpus_path: Path, doc_key: str = "doc_id") -> dict[str, str]:
    """Load `{doc_id: content}` mapping from a JSONL corpus file."""
    return {doc.doc_id: doc.content for doc in load_corpus(corpus_path, doc_key=doc_key)}


def load_qrels(qrels_path: Path) -> dict[str, dict[str, int]]:
    """Load TREC 4-column qrels (`qid 0 doc_id rel`) keeping positive judgments."""
    if not qrels_path.is_file():
        raise FileNotFoundError(f"Qrels file not found: {qrels_path}")
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with qrels_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            qid, _, doc_id, rel_str = parts[0], parts[1], parts[2], parts[3]
            rel = int(rel_str)
            if rel > 0:
                qrels[qid][doc_id] = rel
    return dict(qrels)


def restrict_qrels_to_corpus(
    qrels: dict[str, dict[str, int]], corpus_ids: set[str]
) -> dict[str, dict[str, int]]:
    """Filter gold document judgments to IDs present in the corpus."""
    filtered: dict[str, dict[str, int]] = {}
    for qid, doc_rels in qrels.items():
        keep = {doc_id: rel for doc_id, rel in doc_rels.items() if doc_id in corpus_ids}
        if keep:
            filtered[qid] = keep
    return filtered


def load_turns(
    domain: str,
    split: str,
    settings: Settings | None = None,
    require_gold: bool = True,
) -> list[Turn]:
    """Load Track 2 conversation turns from `benchmark_{split}.json`.

    Matches `official_baseline.py :: _recor_topics` behavior:
    - Topic ID format is `{conversation_id}_turn_{turn_id}`.
    - `"No previous conversation."` is normalized to empty string `""`.
    - Turns without gold doc IDs are skipped when `require_gold=True`.
    """
    cfg = settings or get_settings()
    bench_path = cfg.track2_domain_dir(domain) / f"benchmark_{split}.json"
    if not bench_path.is_file():
        raise FileNotFoundError(f"Benchmark file not found: {bench_path}")

    with bench_path.open("r", encoding="utf-8") as fh:
        conversations = json.load(fh)

    turns: list[Turn] = []
    for conv in conversations:
        conv_id = str(conv["id"])
        for t in conv.get("turns", []):
            gold = t.get("gold_doc_ids") or t.get("supporting_doc_ids") or []
            if require_gold and not gold:
                continue
            hist = t.get("conversation_history", "") or ""
            if hist == "No previous conversation.":
                hist = ""
            turn_id = int(t["turn_id"])
            turns.append(
                Turn(
                    qid=f"{conv_id}_turn_{turn_id}",
                    conversation_id=conv_id,
                    turn_id=turn_id,
                    query=t["query"],
                    conversation_history=hist,
                    gold_doc_ids=[str(g) for g in gold],
                )
            )
    return turns


def load_cranfield_corpus(settings: Settings | None = None) -> list[Document]:
    """Load the isolated Cranfield corpus (`cranfield_data/documents.jsonl`)."""
    cfg = settings or get_settings()
    return load_corpus(cfg.cranfield_data_dir / "documents.jsonl", doc_key="doc_id")


def load_cranfield_queries(settings: Settings | None = None) -> list[tuple[str, str]]:
    """Load Cranfield queries as `(query_id, query_text)` pairs."""
    cfg = settings or get_settings()
    q_path = cfg.cranfield_data_dir / "queries.jsonl"
    if not q_path.is_file():
        raise FileNotFoundError(f"Cranfield queries file not found: {q_path}")
    queries: list[tuple[str, str]] = []
    with q_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            queries.append((str(row["query_id"]), row["query"]))
    return queries


def load_cranfield_qrels(settings: Settings | None = None) -> dict[str, dict[str, int]]:
    """Load Cranfield qrels (`cranfield_data/qrels.txt`)."""
    cfg = settings or get_settings()
    return load_qrels(cfg.cranfield_data_dir / "qrels.txt")
