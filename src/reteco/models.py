"""Pydantic v2 data schemas shared across the RETECO Track 2 retrieval pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

QueryMode = Literal["raw", "concat", "qr"]
SplitName = Literal["train", "dev"]
ModelType = Literal["bm25", "dense"]


class Document(BaseModel):
    """Single passage unit from a domain corpus (`documents.jsonl`)."""

    doc_id: str
    content: str


class Turn(BaseModel):
    """Single target turn in a RETECO Track 2 conversation."""

    qid: str
    conversation_id: str
    turn_id: int
    query: str
    conversation_history: str = ""
    gold_doc_ids: list[str] = Field(default_factory=list)


class ProcessedQuery(BaseModel):
    """Cached query representation ready for lexical or dense retrieval."""

    qid: str
    domain: str
    split: str
    query_mode: QueryMode
    text: str
    original_query: str = ""
    turn_id: int = 1
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScoredDoc(BaseModel):
    """Single ranked document candidate for a query."""

    qid: str
    doc_id: str
    rank: int = Field(ge=1)
    score: float
    run_id: str


class IndexStats(BaseModel):
    """Metadata recorded after building a domain index."""

    domain: str
    index_type: str
    model_name: str
    doc_count: int
    dim: int | None = None
    index_time_sec: float = 0.0
    index_size_bytes: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)


class RunConfig(BaseModel):
    """Configuration snapshot describing how a run was produced."""

    run_id: str
    stage: Literal["retrieve", "fuse", "rerank", "eval", "cranfield"]
    split: str = "dev"
    domains: list[str] = Field(default_factory=list)
    model_versions: dict[str, str] = Field(default_factory=dict)
    query_mode: str | None = None
    query_rewriting_prompt: str | None = None
    preprocessing: dict[str, Any] = Field(default_factory=dict)
    index_config: dict[str, Any] = Field(default_factory=dict)
    ranking_config: dict[str, Any] = Field(default_factory=dict)
    random_seed: int = 20270101
    api_date: str | None = None


class ExperimentRecord(BaseModel):
    """Structured JSONL log entry written to `logs/experiments.jsonl`."""

    run_id: str
    stage: str
    split: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    api_date: str | None = None
    model_versions: dict[str, str] = Field(default_factory=dict)
    query_mode: str | None = None
    query_rewriting_prompt: str | None = None
    preprocessing: dict[str, Any] = Field(default_factory=dict)
    index_config: dict[str, Any] = Field(default_factory=dict)
    ranking_config: dict[str, Any] = Field(default_factory=dict)
    random_seed: int = 20270101
    macro_metrics: dict[str, Any] = Field(default_factory=dict)
    per_domain_ndcg10: dict[str, float] = Field(default_factory=dict)
