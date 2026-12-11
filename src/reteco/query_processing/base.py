"""Base query processor interface and JSONL disk caching helpers."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

from reteco.config import Settings, get_settings
from reteco.models import ProcessedQuery, QueryMode, Turn


class BaseQueryProcessor(ABC):
    """Abstract interface for transforming conversation turns into retrieval queries."""

    mode: QueryMode

    @abstractmethod
    def process_turn(self, turn: Turn, domain: str, split: str) -> ProcessedQuery:
        """Transform a single conversation turn into a ProcessedQuery."""

    def process_batch(
        self, turns: list[Turn], domain: str, split: str
    ) -> list[ProcessedQuery]:
        """Transform a batch of conversation turns into ProcessedQuery objects."""
        return [self.process_turn(t, domain=domain, split=split) for t in turns]


def save_query_cache(queries: list[ProcessedQuery], cache_path: Path) -> Path:
    """Persist processed queries to JSONL (`artifacts/queries/<domain>/<split>_<mode>.jsonl`)."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for q in queries:
            fh.write(q.model_dump_json() + "\n")
    tmp_path.replace(cache_path)
    return cache_path


def load_query_cache(
    cache_path: Path,
    domain: str,
    split: str,
    query_mode: QueryMode,
) -> list[ProcessedQuery]:
    """Load cached queries from JSONL, accepting compatible schema field aliases."""
    if not cache_path.is_file():
        raise FileNotFoundError(f"Query cache not found: {cache_path}")

    items: list[ProcessedQuery] = []
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = (
                row.get("text")
                or row.get("rewritten_query")
                or row.get("query")
                or ""
            )
            items.append(
                ProcessedQuery(
                    qid=str(row["qid"]),
                    domain=str(row.get("domain", domain)),
                    split=str(row.get("split", split)),
                    query_mode=row.get("query_mode", query_mode),
                    text=text,
                    original_query=row.get("original_query", ""),
                    turn_id=int(row.get("turn_id", 1)),
                    metadata=row.get("metadata", {}),
                )
            )
    return items


def load_or_build_queries(
    domain: str,
    split: str,
    query_mode: QueryMode,
    turns: list[Turn],
    processor: BaseQueryProcessor | None = None,
    settings: Settings | None = None,
    force: bool = False,
) -> list[ProcessedQuery]:
    """Load cached queries if available, otherwise build via `processor` and cache."""
    cfg = settings or get_settings()
    cache_path = cfg.query_cache_path(domain, split, query_mode)

    if cache_path.is_file() and not force:
        return load_query_cache(
            cache_path, domain=domain, split=split, query_mode=query_mode
        )

    if processor is None:
        raise FileNotFoundError(
            f"Cached queries for mode '{query_mode}' not found at {cache_path}. "
            "Generate the query cache first or pass a query processor."
        )

    processed = processor.process_batch(turns, domain=domain, split=split)
    save_query_cache(processed, cache_path)
    return processed
