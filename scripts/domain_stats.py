#!/usr/bin/env python3
"""Print per-domain corpus, conversation, and qrels statistics for RETECO Track 2 (RECOR)."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


SOURCE_LABELS = {
    "annotated_data": "StackExchange",
    "bright": "BRIGHT",
}


@dataclass(frozen=True)
class SplitStats:
    """Statistics for a single benchmark split (train or dev)."""

    conversations: int
    turns: int
    max_turn_depth: int
    max_concat_words: int
    qrels_qids: int
    avg_gold_per_qid: float


@dataclass(frozen=True)
class DomainStats:
    """Aggregated statistics for a single RETECO Track 2 domain."""

    domain: str
    source: str
    docs: int
    total_chars: int
    total_words: int
    avg_words: float
    median_words: float
    max_words: int
    docs_over_1500w: int
    docs_over_6000w: int
    train: SplitStats
    dev: SplitStats
    dropped_gold_ids: tuple[str, ...]


def _load_qrels_counts(qrels_path: Path) -> dict[str, int]:
    """Count positive relevance labels per query ID in a TREC qrels file."""
    counts: dict[str, int] = {}
    with qrels_path.open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) >= 4 and int(parts[3]) > 0:
                qid = parts[0]
                counts[qid] = counts.get(qid, 0) + 1
    return counts


def _analyze_split(benchmark_path: Path, qrels_path: Path) -> tuple[SplitStats, set[str]]:
    """Compute conversation, turn-depth, and qrels statistics for one split."""
    with benchmark_path.open(encoding="utf-8") as fh:
        conversations = json.load(fh)

    turn_count = 0
    max_depth = 0
    max_concat_words = 0
    sources: set[str] = set()

    for conv in conversations:
        src = conv.get("metadata", {}).get("source", "")
        if src:
            sources.add(src)
        for turn in conv.get("turns", []):
            turn_count += 1
            max_depth = max(max_depth, int(turn.get("turn_id", 0)))
            history = turn.get("conversation_history", "")
            if history == "No previous conversation.":
                history = ""
            concat_text = f"{history} {turn.get('query', '')}".strip()
            max_concat_words = max(max_concat_words, len(concat_text.split()))

    qrels_counts = _load_qrels_counts(qrels_path)
    avg_gold = (
        sum(qrels_counts.values()) / len(qrels_counts) if qrels_counts else 0.0
    )

    stats = SplitStats(
        conversations=len(conversations),
        turns=turn_count,
        max_turn_depth=max_depth,
        max_concat_words=max_concat_words,
        qrels_qids=len(qrels_counts),
        avg_gold_per_qid=avg_gold,
    )
    return stats, sources


def _analyze_documents(docs_path: Path) -> tuple[int, int, int, float, float, int, int, int]:
    """Stream documents.jsonl and return length statistics."""
    word_lengths: list[int] = []
    total_chars = 0
    over_1500 = 0
    over_6000 = 0

    with docs_path.open(encoding="utf-8") as fh:
        for line in fh:
            content = json.loads(line).get("content", "")
            total_chars += len(content)
            words = len(content.split())
            word_lengths.append(words)
            if words > 1500:
                over_1500 += 1
            if words > 6000:
                over_6000 += 1

    doc_count = len(word_lengths)
    total_words = sum(word_lengths)
    avg_words = total_words / doc_count if doc_count else 0.0
    median_words = statistics.median(word_lengths) if word_lengths else 0.0
    max_words = max(word_lengths) if word_lengths else 0
    return (
        doc_count,
        total_chars,
        total_words,
        avg_words,
        median_words,
        max_words,
        over_1500,
        over_6000,
    )


def _format_source(raw_sources: Iterable[str]) -> str:
    """Map raw benchmark source identifiers to human-readable labels."""
    labels = sorted({SOURCE_LABELS.get(s, s) for s in raw_sources if s})
    return ", ".join(labels) if labels else "Unknown"


def collect_domain_stats(
    data_dir: Path,
    manifest_path: Path | None = None,
) -> list[DomainStats]:
    """Collect statistics for every domain subdirectory under data_dir."""
    dropped_by_domain: dict[str, tuple[str, ...]] = {}
    if manifest_path and manifest_path.exists():
        with manifest_path.open(encoding="utf-8") as fh:
            manifest = json.load(fh)
        for dom, info in manifest.get("track2_recor", {}).items():
            dropped = tuple(info.get("dropped_gold_ids", []))
            if dropped:
                dropped_by_domain[dom] = dropped

    results: list[DomainStats] = []
    for domain_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        domain = domain_dir.name
        (
            docs,
            total_chars,
            total_words,
            avg_words,
            median_words,
            max_words,
            over_1500,
            over_6000,
        ) = _analyze_documents(domain_dir / "documents.jsonl")
        train_stats, train_sources = _analyze_split(
            domain_dir / "benchmark_train.json",
            domain_dir / "qrels_train.txt",
        )
        dev_stats, dev_sources = _analyze_split(
            domain_dir / "benchmark_dev.json",
            domain_dir / "qrels_dev.txt",
        )
        results.append(
            DomainStats(
                domain=domain,
                source=_format_source(train_sources | dev_sources),
                docs=docs,
                total_chars=total_chars,
                total_words=total_words,
                avg_words=avg_words,
                median_words=median_words,
                max_words=max_words,
                docs_over_1500w=over_1500,
                docs_over_6000w=over_6000,
                train=train_stats,
                dev=dev_stats,
                dropped_gold_ids=dropped_by_domain.get(domain, ()),
            )
        )
    return results


def sort_stats(stats: list[DomainStats], sort_by: str) -> list[DomainStats]:
    """Sort domain stats according to the requested key."""
    if sort_by == "docs":
        return sorted(stats, key=lambda s: s.docs)
    if sort_by == "words":
        return sorted(stats, key=lambda s: s.total_words)
    if sort_by == "source":
        return sorted(stats, key=lambda s: (s.source != "StackExchange", s.docs, s.domain))
    return sorted(stats, key=lambda s: s.domain)


def _build_rows(stats: list[DomainStats]) -> tuple[list[str], list[list[str]], list[str]]:
    """Build headers, data rows, and a summary row for tabular output."""
    headers = [
        "Domain",
        "Source",
        "Docs",
        "Total Words",
        "Avg / Med / Max (w)",
        ">1500w",
        "Train (C/T)",
        "Dev (C/T)",
        "Max T",
        "Avg Gold (Tr/Dv)",
    ]
    rows: list[list[str]] = []
    for s in stats:
        max_t = max(s.train.max_turn_depth, s.dev.max_turn_depth)
        rows.append(
            [
                s.domain,
                s.source,
                f"{s.docs:,}",
                f"{s.total_words:,}",
                f"{s.avg_words:.1f} / {s.median_words:.0f} / {s.max_words:,}",
                f"{s.docs_over_1500w:,}",
                f"{s.train.conversations} / {s.train.turns}",
                f"{s.dev.conversations} / {s.dev.turns}",
                f"T{max_t}",
                f"{s.train.avg_gold_per_qid:.2f} / {s.dev.avg_gold_per_qid:.2f}",
            ]
        )

    total_docs = sum(s.docs for s in stats)
    total_words = sum(s.total_words for s in stats)
    total_over_1500 = sum(s.docs_over_1500w for s in stats)
    total_tr_c = sum(s.train.conversations for s in stats)
    total_tr_t = sum(s.train.turns for s in stats)
    total_dv_c = sum(s.dev.conversations for s in stats)
    total_dv_t = sum(s.dev.turns for s in stats)
    global_max_w = max((s.max_words for s in stats), default=0)
    global_max_t = max(
        (max(s.train.max_turn_depth, s.dev.max_turn_depth) for s in stats),
        default=0,
    )
    weighted_avg_w = total_words / total_docs if total_docs else 0.0
    macro_tr_gold = (
        sum(s.train.avg_gold_per_qid for s in stats) / len(stats) if stats else 0.0
    )
    macro_dv_gold = (
        sum(s.dev.avg_gold_per_qid for s in stats) / len(stats) if stats else 0.0
    )

    summary = [
        f"TOTAL ({len(stats)})",
        "All",
        f"{total_docs:,}",
        f"{total_words:,}",
        f"{weighted_avg_w:.1f} / - / {global_max_w:,}",
        f"{total_over_1500:,}",
        f"{total_tr_c} / {total_tr_t:,}",
        f"{total_dv_c} / {total_dv_t:,}",
        f"T{global_max_t}",
        f"{macro_tr_gold:.2f} / {macro_dv_gold:.2f}",
    ]
    return headers, rows, summary


def render_table(stats: list[DomainStats]) -> str:
    """Render an aligned plain-text table plus corpus-wide notes."""
    headers, rows, summary = _build_rows(stats)
    all_rows = [headers, *rows, summary]
    widths = [max(len(row[i]) for row in all_rows) for i in range(len(headers))]

    def fmt_row(row: list[str]) -> str:
        cells = [
            row[0].ljust(widths[0]),
            row[1].ljust(widths[1]),
            *[row[i].rjust(widths[i]) for i in range(2, len(row))],
        ]
        return " | ".join(cells)

    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt_row(headers), sep]
    lines.extend(fmt_row(r) for r in rows)
    lines.append(sep)
    lines.append(fmt_row(summary))

    total_chars = sum(s.total_chars for s in stats)
    total_over_6000 = sum(s.docs_over_6000w for s in stats)
    max_concat = max(
        (max(s.train.max_concat_words, s.dev.max_concat_words) for s in stats),
        default=0,
    )
    lines.append("")
    lines.append(
        f"Notes: total_chars={total_chars:,} | docs>6000w={total_over_6000} | max_concat_query_words={max_concat}"
    )
    dropped = [(s.domain, list(s.dropped_gold_ids)) for s in stats if s.dropped_gold_ids]
    if dropped:
        dropped_str = ", ".join(f"{dom}: {ids}" for dom, ids in dropped)
        lines.append(f"Dropped gold IDs (split_manifest.json): {dropped_str}")
    return "\n".join(lines)


def render_markdown(stats: list[DomainStats]) -> str:
    """Render a GitHub-Flavored Markdown table."""
    headers, rows, summary = _build_rows(stats)
    align = [":---", ":---", *(["---:"] * (len(headers) - 2))]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    lines.append("| **" + "** | **".join(summary) + "** |")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Print per-domain dataset statistics for RETECO Track 2 (RECOR)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=repo_root / "reteco_data" / "track2_recor",
        help="Path to reteco_data/track2_recor directory.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=repo_root / "reteco_data" / "split_manifest.json",
        help="Optional path to split_manifest.json for dropped_gold_ids.",
    )
    parser.add_argument(
        "--sort",
        choices=("source", "name", "docs", "words"),
        default="source",
        help="Sort order for domains (default: source).",
    )
    parser.add_argument(
        "--format",
        choices=("table", "markdown", "json"),
        default="table",
        help="Output format (default: table).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    if not args.data_dir.is_dir():
        print(f"Error: data directory not found: {args.data_dir}", file=sys.stderr)
        return 1

    stats = sort_stats(collect_domain_stats(args.data_dir, args.manifest), args.sort)
    if args.format == "json":
        print(json.dumps([asdict(s) for s in stats], indent=2, ensure_ascii=False))
    elif args.format == "markdown":
        print(render_markdown(stats))
    else:
        print(render_table(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
