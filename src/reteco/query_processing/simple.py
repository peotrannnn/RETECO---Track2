"""Simple query processors (`raw` and `concat`) matching official_baseline.py."""

from __future__ import annotations

from reteco.models import ProcessedQuery, QueryMode, Turn
from reteco.query_processing.base import BaseQueryProcessor


class RawQueryProcessor(BaseQueryProcessor):
    """Use only the current turn query (`official_baseline.py :: topics_2a`)."""

    mode: QueryMode = "raw"

    def process_turn(self, turn: Turn, domain: str, split: str) -> ProcessedQuery:
        return ProcessedQuery(
            qid=turn.qid,
            domain=domain,
            split=split,
            query_mode=self.mode,
            text=turn.query,
            original_query=turn.query,
            turn_id=turn.turn_id,
        )


class ConcatHistoryProcessor(BaseQueryProcessor):
    """Concatenate current query with conversation history (`topics_2a_hist`)."""

    mode: QueryMode = "concat"

    def process_turn(self, turn: Turn, domain: str, split: str) -> ProcessedQuery:
        parts = [turn.query]
        hist = (turn.conversation_history or "").strip()
        if hist and hist != "No previous conversation.":
            parts.append(f"Conversation History:\n{hist}")
        return ProcessedQuery(
            qid=turn.qid,
            domain=domain,
            split=split,
            query_mode=self.mode,
            text="\n\n".join(parts),
            original_query=turn.query,
            turn_id=turn.turn_id,
        )


def get_simple_query_processor(query_mode: QueryMode) -> BaseQueryProcessor | None:
    """Return built-in processor for `raw`/`concat`, or None for external `qr`."""
    if query_mode == "raw":
        return RawQueryProcessor()
    if query_mode == "concat":
        return ConcatHistoryProcessor()
    return None
