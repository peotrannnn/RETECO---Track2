"""Base retriever interface for lexical and dense retrieval models."""

from __future__ import annotations

from abc import ABC, abstractmethod

from reteco.models import ProcessedQuery, ScoredDoc


class BaseRetriever(ABC):
    """Abstract retriever returning ranked ScoredDoc candidates per query ID."""

    run_tag: str = "retriever"

    @abstractmethod
    def retrieve(
        self,
        queries: list[ProcessedQuery],
        top_k: int = 1000,
    ) -> dict[str, list[ScoredDoc]]:
        """Retrieve up to `top_k` candidates for each processed query."""

    def close(self) -> None:
        """Release any held memory or index handles."""
        return None
