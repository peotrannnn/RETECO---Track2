"""Diagnostic evaluation analyzer: Table 1, Table 2 (domain x turn depth),
Best/Worst error analysis, and Running Example tracing.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from reteco.config import DOMAINS, Settings, get_settings
from reteco.data_loader import (
    load_corpus_map,
    load_qrels,
    load_turns,
    resolve_domains,
    restrict_qrels_to_corpus,
)
from reteco.evaluation.eval_runner import load_run_metadata
from reteco.evaluation.trec_io import read_trec_run
from reteco.models import QueryMode, Turn
from reteco.query_processing.base import load_query_cache
from reteco.utilities.ir_metrics import ndcg_at_k

TURN_BUCKETS: tuple[str, ...] = ("T1", "T2", "T3", "T4", "T5+")
_COREF_RE = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|such|former|latter|same|above)\b",
    re.IGNORECASE,
)


def turn_bucket(qid: str) -> str:
    """Map `<conv_id>_turn_<t>` to `T1`, `T2`, `T3`, `T4`, or `T5+` (matching scorer.py)."""
    if "_turn_" in qid:
        try:
            t = int(qid.rsplit("_turn_", 1)[1])
            return "T5+" if t >= 5 else f"T{t}"
        except ValueError:
            pass
    return "T?"


def _snippet(text: str, max_chars: int = 220) -> str:
    """Compact whitespace and truncate long text for readable tables/reports."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def load_run_summary(run_id: str, settings: Settings | None = None) -> dict[str, Any]:
    """Load `runs/<run_id>/summary.json`, raising a clear error if missing."""
    cfg = settings or get_settings()
    summary_path = cfg.run_dir(run_id) / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Run summary not found at {summary_path}. Run `reteco eval --run {run_id}` first."
        )
    return json.loads(summary_path.read_text(encoding="utf-8"))


def build_table1_comparison(
    run_ids: list[str],
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Build Table 1 rows comparing overall macro metrics across runs."""
    cfg = settings or get_settings()
    rows: list[dict[str, Any]] = []
    for run_id in run_ids:
        summary = load_run_summary(run_id, settings=cfg)
        meta = load_run_metadata(run_id, settings=cfg)
        macro = summary.get("macro_average", {})
        rows.append(
            {
                "run_id": run_id,
                "split": summary.get("split", meta.split if meta else ""),
                "stage": meta.stage if meta else "",
                "query_mode": meta.query_mode if meta else "",
                "models": meta.model_versions if meta else {},
                "num_domains": macro.get("num_domains", len(summary.get("domains", []))),
                "num_topics": macro.get("num_topics", 0),
                "NDCG@10": macro.get("NDCG@10", 0.0),
                "MAP@10": macro.get("MAP@10", 0.0),
                "Recall@10": macro.get("Recall@10", 0.0),
                "MRR": macro.get("MRR", 0.0),
                "P@10": macro.get("P@10", 0.0),
            }
        )
    return rows


def render_table1_markdown(rows: list[dict[str, Any]]) -> str:
    """Render Table 1 (overall model comparison) as a GitHub-Flavored Markdown table."""
    headers = [
        "Run ID",
        "Split",
        "Query Mode",
        "Domains",
        "Topics",
        "nDCG@10",
        "MAP@10",
        "Recall@10",
        "MRR",
        "P@10",
    ]
    align = [":---", ":---", ":---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{r['run_id']}`",
                    str(r.get("split") or "-"),
                    str(r.get("query_mode") or "-"),
                    str(r.get("num_domains", 0)),
                    str(r.get("num_topics", 0)),
                    f"{float(r.get('NDCG@10', 0.0)):.4f}",
                    f"{float(r.get('MAP@10', 0.0)):.4f}",
                    f"{float(r.get('Recall@10', 0.0)):.4f}",
                    f"{float(r.get('MRR', 0.0)):.4f}",
                    f"{float(r.get('P@10', 0.0)):.4f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def build_table2_breakdown(
    run_ids: list[str],
    domains: list[str] | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Build Table 2 breakdowns: per-domain `nDCG@10` and turn-depth (`T1..T5+`)."""
    cfg = settings or get_settings()
    summaries = {rid: load_run_summary(rid, settings=cfg) for rid in run_ids}

    if domains is None:
        present = {
            dom
            for s in summaries.values()
            for dom in s.get("per_domain", {}).keys()
        }
        ordered_domains = [d for d in DOMAINS if d in present]
    else:
        ordered_domains = list(domains)

    domain_rows: list[dict[str, Any]] = []
    for dom in ordered_domains:
        row: dict[str, Any] = {"domain": dom, "scores": {}}
        for rid in run_ids:
            dom_metrics = summaries[rid].get("per_domain", {}).get(dom)
            row["scores"][rid] = (
                float(dom_metrics["NDCG@10"])
                if dom_metrics and "NDCG@10" in dom_metrics
                else None
            )
        domain_rows.append(row)

    macro_domain_row: dict[str, Any] = {"domain": "Macro-Average", "scores": {}}
    for rid in run_ids:
        vals = [
            r["scores"][rid]
            for r in domain_rows
            if r["scores"].get(rid) is not None
        ]
        macro_domain_row["scores"][rid] = (
            round(sum(vals) / len(vals), 5) if vals else None
        )

    turn_rows: list[dict[str, Any]] = []
    for bucket in TURN_BUCKETS:
        row = {"turn_bucket": bucket, "scores": {}}
        for rid in run_ids:
            per_dom_vals = [
                float(summaries[rid]["per_domain"][dom]["by_turn"][bucket])
                for dom in ordered_domains
                if dom in summaries[rid].get("per_domain", {})
                and isinstance(summaries[rid]["per_domain"][dom].get("by_turn"), dict)
                and bucket in summaries[rid]["per_domain"][dom]["by_turn"]
            ]
            if per_dom_vals:
                row["scores"][rid] = round(sum(per_dom_vals) / len(per_dom_vals), 5)
            else:
                macro_turn = summaries[rid].get("macro_average", {}).get("by_turn", {})
                row["scores"][rid] = (
                    float(macro_turn[bucket]) if bucket in macro_turn else None
                )
        turn_rows.append(row)

    return {
        "run_ids": run_ids,
        "domains": ordered_domains,
        "per_domain": domain_rows,
        "macro_average": macro_domain_row,
        "by_turn": turn_rows,
    }


def render_table2_markdown(table2: dict[str, Any]) -> str:
    """Render Table 2 (domain breakdown & turn-depth breakdown) as Markdown."""
    run_ids: list[str] = table2["run_ids"]
    lines: list[str] = []

    # 2a. Per-domain nDCG@10
    lines.append("### Bảng 2a — Phân rã nDCG@10 theo Domain")
    lines.append("")
    headers_dom = ["Domain", *[f"`{rid}`" for rid in run_ids]]
    align_dom = [":---", *(["---:"] * len(run_ids))]
    lines.append("| " + " | ".join(headers_dom) + " |")
    lines.append("| " + " | ".join(align_dom) + " |")

    for row in table2["per_domain"]:
        cells = [f"`{row['domain']}`"]
        for rid in run_ids:
            val = row["scores"].get(rid)
            cells.append(f"{val:.4f}" if val is not None else "-")
        lines.append("| " + " | ".join(cells) + " |")

    macro = table2["macro_average"]
    macro_cells = [f"**{macro['domain']}**"]
    for rid in run_ids:
        val = macro["scores"].get(rid)
        macro_cells.append(f"**{val:.4f}**" if val is not None else "-")
    lines.append("| " + " | ".join(macro_cells) + " |")
    lines.append("")

    # 2b. Turn-depth nDCG@10
    lines.append("### Bảng 2b — Phân rã nDCG@10 theo Độ sâu Lượt thoại (T1..T5+)")
    lines.append("")
    headers_turn = ["Turn Depth", *[f"`{rid}`" for rid in run_ids]]
    align_turn = [":---", *(["---:"] * len(run_ids))]
    lines.append("| " + " | ".join(headers_turn) + " |")
    lines.append("| " + " | ".join(align_turn) + " |")
    for row in table2["by_turn"]:
        cells = [f"**{row['turn_bucket']}**"]
        for rid in run_ids:
            val = row["scores"].get(rid)
            cells.append(f"{val:.4f}" if val is not None else "-")
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


def score_run_per_query(
    run_id: str,
    domain: str,
    split: str,
    k: int = 10,
    settings: Settings | None = None,
) -> dict[str, float]:
    """Compute turn-level `nDCG@k` for every scored topic in a domain run."""
    cfg = settings or get_settings()
    dom_dir = cfg.track2_domain_dir(domain)
    corpus_map = load_corpus_map(dom_dir / "documents.jsonl", doc_key="doc_id")
    qrels = restrict_qrels_to_corpus(
        load_qrels(dom_dir / f"qrels_{split}.txt"),
        set(corpus_map.keys()),
    )
    run = read_trec_run(cfg.domain_run_dir(run_id, domain) / "run.trec")

    per_qid: dict[str, float] = {}
    for qid, rels in qrels.items():
        gold_ids = {doc_id for doc_id, rel in rels.items() if rel > 0}
        ranked = [d.doc_id for d in run.get(qid, [])]
        per_qid[qid] = round(ndcg_at_k(ranked, gold_ids, k=k), 5)
    return per_qid


def _load_cached_query_texts(
    domain: str,
    split: str,
    settings: Settings,
) -> dict[str, dict[str, str]]:
    """Load any cached `raw`/`concat`/`qr` query texts for `domain`/`split` without API calls."""
    by_mode: dict[str, dict[str, str]] = {}
    for mode in ("raw", "concat", "qr"):
        mode_typed: QueryMode = mode  # type: ignore[assignment]
        cache_path = settings.query_cache_path(domain, split, mode_typed)
        if cache_path.is_file():
            items = load_query_cache(
                cache_path, domain=domain, split=split, query_mode=mode_typed
            )
            by_mode[mode] = {pq.qid: pq.text for pq in items}
    return by_mode


def _build_case_detail(
    domain: str,
    split: str,
    turn: Turn,
    gold_ids: set[str],
    run_ids: list[str],
    runs_by_id: dict[str, dict[str, list[Any]]],
    scores_by_id: dict[str, dict[str, float]],
    corpus_map: dict[str, str],
    cached_queries: dict[str, dict[str, str]],
    baseline_run_id: str,
    target_run_id: str,
    top_k_docs: int,
) -> dict[str, Any]:
    """Assemble full diagnostic payload for one query turn."""
    qid = turn.qid
    base_score = scores_by_id[baseline_run_id].get(qid, 0.0)
    target_score = scores_by_id[target_run_id].get(qid, 0.0)

    top_docs: dict[str, list[dict[str, Any]]] = {}
    for rid in run_ids:
        entries = []
        for cand in runs_by_id[rid].get(qid, [])[:top_k_docs]:
            entries.append(
                {
                    "rank": cand.rank,
                    "doc_id": cand.doc_id,
                    "score": round(float(cand.score), 6),
                    "is_gold": cand.doc_id in gold_ids,
                    "snippet": _snippet(corpus_map.get(cand.doc_id, ""), max_chars=200),
                }
            )
        top_docs[rid] = entries

    gold_docs = [
        {
            "doc_id": doc_id,
            "snippet": _snippet(corpus_map.get(doc_id, ""), max_chars=240),
        }
        for doc_id in sorted(gold_ids)
    ]

    queries_map: dict[str, str] = {}
    for mode, mapping in cached_queries.items():
        if qid in mapping:
            queries_map[mode] = mapping[qid]

    return {
        "qid": qid,
        "domain": domain,
        "turn_id": turn.turn_id,
        "turn_bucket": turn_bucket(qid),
        "original_query": turn.query,
        "conversation_history": turn.conversation_history,
        "queries": queries_map,
        "gold_doc_ids": sorted(gold_ids),
        "gold_docs": gold_docs,
        "scores": {rid: scores_by_id[rid].get(qid, 0.0) for rid in run_ids},
        "delta": round(target_score - base_score, 5),
        "top_docs": top_docs,
    }


def extract_best_worst_cases(
    baseline_run_id: str,
    target_run_id: str,
    extra_run_ids: list[str] | None = None,
    domains: list[str] | None = None,
    split: str = "dev",
    top_n_cases: int = 2,
    top_k_docs: int = 5,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Extract Best Cases and Worst Cases comparing `baseline_run_id` vs `target_run_id`."""
    cfg = settings or get_settings()
    run_ids: list[str] = []
    for rid in [baseline_run_id, *(extra_run_ids or []), target_run_id]:
        if rid not in run_ids:
            run_ids.append(rid)

    target_domains = domains or resolve_domains("all")
    all_candidates: list[dict[str, Any]] = []

    for domain in target_domains:
        # Skip domains missing any compared run
        if not all(
            (cfg.domain_run_dir(rid, domain) / "run.trec").is_file()
            for rid in run_ids
        ):
            continue

        dom_dir = cfg.track2_domain_dir(domain)
        corpus_map = load_corpus_map(dom_dir / "documents.jsonl", doc_key="doc_id")
        qrels = restrict_qrels_to_corpus(
            load_qrels(dom_dir / f"qrels_{split}.txt"),
            set(corpus_map.keys()),
        )
        turns_by_qid = {
            t.qid: t
            for t in load_turns(domain=domain, split=split, settings=cfg)
        }
        cached_queries = _load_cached_query_texts(domain, split, cfg)

        runs_by_id = {
            rid: read_trec_run(cfg.domain_run_dir(rid, domain) / "run.trec")
            for rid in run_ids
        }
        scores_by_id: dict[str, dict[str, float]] = {}
        for rid, run_map in runs_by_id.items():
            scores_by_id[rid] = {
                qid: round(
                    ndcg_at_k(
                        [d.doc_id for d in run_map.get(qid, [])],
                        {d for d, rel in rels.items() if rel > 0},
                        k=10,
                    ),
                    5,
                )
                for qid, rels in qrels.items()
            }

        for qid, rels in qrels.items():
            turn = turns_by_qid.get(qid)
            if turn is None:
                continue
            gold_ids = {d for d, rel in rels.items() if rel > 0}
            all_candidates.append(
                _build_case_detail(
                    domain=domain,
                    split=split,
                    turn=turn,
                    gold_ids=gold_ids,
                    run_ids=run_ids,
                    runs_by_id=runs_by_id,
                    scores_by_id=scores_by_id,
                    corpus_map=corpus_map,
                    cached_queries=cached_queries,
                    baseline_run_id=baseline_run_id,
                    target_run_id=target_run_id,
                    top_k_docs=top_k_docs,
                )
            )

    best_sorted = sorted(
        all_candidates,
        key=lambda c: (
            -c["delta"],
            -c["scores"][target_run_id],
            -(1 if c["turn_id"] >= 2 else 0),
            c["qid"],
        ),
    )
    worst_sorted = sorted(
        all_candidates,
        key=lambda c: (
            c["delta"],
            c["scores"][target_run_id],
            -(1 if c["turn_id"] >= 2 else 0),
            c["qid"],
        ),
    )

    best_cases = best_sorted[:top_n_cases]
    best_qids = {(c["domain"], c["qid"]) for c in best_cases}
    worst_cases = [
        c for c in worst_sorted if (c["domain"], c["qid"]) not in best_qids
    ][:top_n_cases]

    return {
        "baseline_run": baseline_run_id,
        "target_run": target_run_id,
        "run_ids": run_ids,
        "split": split,
        "num_evaluated_queries": len(all_candidates),
        "best_cases": best_cases,
        "worst_cases": worst_cases,
    }


def find_running_examples(
    baseline_run_id: str,
    target_run_id: str,
    extra_run_ids: list[str] | None = None,
    domains: list[str] | None = None,
    split: str = "dev",
    top_n: int = 5,
    top_k_docs: int = 5,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Find ideal Running Examples (`turn_id >= 2`, coreference, high gain) for slides."""
    cfg = settings or get_settings()
    analysis = extract_best_worst_cases(
        baseline_run_id=baseline_run_id,
        target_run_id=target_run_id,
        extra_run_ids=extra_run_ids,
        domains=domains,
        split=split,
        top_n_cases=500,
        top_k_docs=top_k_docs,
        settings=cfg,
    )
    # Re-rank candidates favoring turn_id >= 2, explicit coreference markers, and large delta
    run_ids = analysis["run_ids"]
    target_domains = domains or resolve_domains("all")
    candidates: list[dict[str, Any]] = []

    for domain in target_domains:
        if not all(
            (cfg.domain_run_dir(rid, domain) / "run.trec").is_file()
            for rid in run_ids
        ):
            continue
        dom_dir = cfg.track2_domain_dir(domain)
        corpus_map = load_corpus_map(dom_dir / "documents.jsonl", doc_key="doc_id")
        qrels = restrict_qrels_to_corpus(
            load_qrels(dom_dir / f"qrels_{split}.txt"),
            set(corpus_map.keys()),
        )
        turns_by_qid = {
            t.qid: t
            for t in load_turns(domain=domain, split=split, settings=cfg)
        }
        cached_queries = _load_cached_query_texts(domain, split, cfg)
        runs_by_id = {
            rid: read_trec_run(cfg.domain_run_dir(rid, domain) / "run.trec")
            for rid in run_ids
        }
        scores_by_id = {
            rid: {
                qid: round(
                    ndcg_at_k(
                        [d.doc_id for d in run_map.get(qid, [])],
                        {d for d, rel in rels.items() if rel > 0},
                        k=10,
                    ),
                    5,
                )
                for qid, rels in qrels.items()
            }
            for rid, run_map in runs_by_id.items()
        }

        for qid, rels in qrels.items():
            turn = turns_by_qid.get(qid)
            if turn is None or turn.turn_id < 2:
                continue
            has_coref = bool(_COREF_RE.search(turn.query))
            base_s = scores_by_id[baseline_run_id].get(qid, 0.0)
            tgt_s = scores_by_id[target_run_id].get(qid, 0.0)
            if tgt_s <= base_s:
                continue
            gold_ids = {d for d, rel in rels.items() if rel > 0}
            detail = _build_case_detail(
                domain=domain,
                split=split,
                turn=turn,
                gold_ids=gold_ids,
                run_ids=run_ids,
                runs_by_id=runs_by_id,
                scores_by_id=scores_by_id,
                corpus_map=corpus_map,
                cached_queries=cached_queries,
                baseline_run_id=baseline_run_id,
                target_run_id=target_run_id,
                top_k_docs=top_k_docs,
            )
            detail["has_coreference"] = has_coref
            detail["short_query"] = len(turn.query.split()) <= 20
            candidates.append(detail)

    candidates.sort(
        key=lambda c: (
            -(1 if c["has_coreference"] else 0),
            -(1 if c["short_query"] else 0),
            -c["delta"],
            -c["scores"][target_run_id],
            c["qid"],
        )
    )
    return candidates[:top_n]


def render_error_analysis_markdown(
    cases_payload: dict[str, Any],
    running_examples: list[dict[str, Any]] | None = None,
) -> str:
    """Render Best Cases, Worst Cases, and Running Example candidates in Markdown."""
    lines: list[str] = []
    run_ids: list[str] = cases_payload["run_ids"]

    def _append_cases(title: str, cases: list[dict[str, Any]]) -> None:
        lines.append(f"### {title}")
        lines.append("")
        if not cases:
            lines.append("_Không có mẫu phù hợp._")
            lines.append("")
            return
        for idx, c in enumerate(cases, start=1):
            lines.append(
                f"#### Case {idx}: `{c['domain']}` / `{c['qid']}` ({c['turn_bucket']}, "
                f"delta={c['delta']:+.4f})"
            )
            lines.append(f"- **Original Query (`T{c['turn_id']}`):** {c['original_query']}")
            if c.get("conversation_history"):
                lines.append(
                    f"- **Conversation History:** {_snippet(c['conversation_history'], 260)}"
                )
            for mode in ("concat", "qr"):
                if mode in c.get("queries", {}):
                    lines.append(f"- **Query (`{mode}`):** {_snippet(c['queries'][mode], 260)}")
            score_str = " | ".join(f"`{rid}`: {c['scores'][rid]:.4f}" for rid in run_ids)
            lines.append(f"- **nDCG@10:** {score_str}")
            lines.append(f"- **Gold Docs:** {', '.join(f'`{g}`' for g in c['gold_doc_ids'])}")
            lines.append("")
            lines.append("| Rank | " + " | ".join(f"`{rid}`" for rid in run_ids) + " |")
            lines.append("| ---: | " + " | ".join(":---" for _ in run_ids) + " |")
            max_rows = max((len(c["top_docs"].get(rid, [])) for rid in run_ids), default=0)
            for r_idx in range(max_rows):
                cols = [str(r_idx + 1)]
                for rid in run_ids:
                    docs = c["top_docs"].get(rid, [])
                    if r_idx < len(docs):
                        d = docs[r_idx]
                        mark = " **[GOLD]**" if d["is_gold"] else ""
                        cols.append(f"`{d['doc_id']}` ({d['score']:.4f}){mark}")
                    else:
                        cols.append("-")
                lines.append("| " + " | ".join(cols) + " |")
            lines.append("")

    _append_cases("Best Cases", cases_payload.get("best_cases", []))
    _append_cases("Worst Cases", cases_payload.get("worst_cases", []))

    if running_examples is not None:
        _append_cases("Running Example Candidates (turn_id >= 2)", running_examples)

    return "\n".join(lines)


def generate_analysis_report(
    run_ids: list[str],
    out_dir: Path,
    baseline_run_id: str | None = None,
    target_run_id: str | None = None,
    domains: list[str] | None = None,
    split: str | None = None,
    top_n_cases: int = 2,
    top_k_docs: int = 5,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Generate Table 1, Table 2, Error Analysis, and Running Example report files."""
    if not run_ids:
        raise ValueError("`run_ids` must contain at least one run ID.")

    cfg = settings or get_settings()
    table1 = build_table1_comparison(run_ids, settings=cfg)
    resolved_split = split or table1[0].get("split") or "dev"
    table2 = build_table2_breakdown(run_ids, domains=domains, settings=cfg)

    base_rid = baseline_run_id or run_ids[0]
    tgt_rid = target_run_id or run_ids[-1]
    extra_rids = [r for r in run_ids if r not in (base_rid, tgt_rid)]

    cases = extract_best_worst_cases(
        baseline_run_id=base_rid,
        target_run_id=tgt_rid,
        extra_run_ids=extra_rids,
        domains=table2["domains"],
        split=resolved_split,
        top_n_cases=top_n_cases,
        top_k_docs=top_k_docs,
        settings=cfg,
    )
    running_examples = find_running_examples(
        baseline_run_id=base_rid,
        target_run_id=tgt_rid,
        extra_run_ids=extra_rids,
        domains=table2["domains"],
        split=resolved_split,
        top_n=3,
        top_k_docs=top_k_docs,
        settings=cfg,
    )

    payload = {
        "split": resolved_split,
        "run_ids": run_ids,
        "table1": table1,
        "table2": table2,
        "error_analysis": cases,
        "running_examples": running_examples,
    }

    md_sections = [
        f"# RETECO Track 2 — Analysis Report (`{resolved_split}`)",
        "",
        "## Bảng 1 — So sánh tổng hợp các cấu hình",
        "",
        render_table1_markdown(table1),
        "",
        "## Bảng 2 — Phân rã chi tiết",
        "",
        render_table2_markdown(table2),
        "",
        "## Phân tích lỗi & Running Example",
        "",
        render_error_analysis_markdown(cases, running_examples=running_examples),
    ]
    md_text = "\n".join(md_sections)

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "analysis_summary.json"
    md_path = out_dir / "analysis_report.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")

    return {
        "json_path": str(json_path),
        "md_path": str(md_path),
        "table1": table1,
        "table2": table2,
        "num_evaluated_queries": cases["num_evaluated_queries"],
        "num_running_examples": len(running_examples),
    }


def export_bm25_term_stats_report(
    out_dir: Path,
    domains: list[str] | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Aggregate cached `term_stats.json` across 11 domains into Section 2 tables."""
    cfg = settings or get_settings()
    target_domains = domains or list(DOMAINS)
    rows: list[dict[str, Any]] = []
    for dom in target_domains:
        stats_file = cfg.index_dir(dom, "bm25") / "term_stats.json"
        if stats_file.is_file():
            rows.append(json.loads(stats_file.read_text(encoding="utf-8")))

    if not rows:
        raise FileNotFoundError(
            "No BM25 `term_stats.json` files found. Build BM25 indexes first."
        )

    total_docs = sum(int(r.get("doc_count", 0)) for r in rows)
    avg_before = sum(int(r.get("unique_terms_before") or 0) for r in rows) / len(rows)
    avg_after = sum(int(r.get("unique_terms_after") or 0) for r in rows) / len(rows)
    avg_ret = sum(float(r.get("retention_pct") or 0.0) for r in rows) / len(rows)
    total_time = sum(float(r.get("index_time_sec") or 0.0) for r in rows)
    total_bytes = sum(int(r.get("index_size_bytes") or 0) for r in rows)

    md_lines = [
        "# RETECO Track 2 — Thống kê Chọn Term & Chỉ mục BM25 (11 Domains)",
        "",
        "| Domain | Số tài liệu | Unique Term trước lọc | Unique Term sau lọc | Tỷ lệ giữ lại (%) | Thời gian (s) | Dung lượng (MB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        before_val = r.get("unique_terms_before")
        ret_val = r.get("retention_pct")
        mb = float(r.get("index_size_bytes") or 0) / (1024 * 1024)
        md_lines.append(
            "| "
            + " | ".join(
                [
                    f"`{r['domain']}`",
                    f"{int(r['doc_count']):,}",
                    f"{int(before_val):,}" if before_val is not None else "-",
                    f"{int(r['unique_terms_after']):,}",
                    f"{float(ret_val):.2f}%" if ret_val is not None else "-",
                    f"{float(r.get('index_time_sec') or 0.0):.2f}",
                    f"{mb:.2f}",
                ]
            )
            + " |"
        )
    md_lines.append(
        "| "
        + " | ".join(
            [
                f"**Trung bình ({len(rows)} domains)**",
                f"**{total_docs:,}** *(tổng)*",
                f"**{avg_before:,.1f}**",
                f"**{avg_after:,.1f}**",
                f"**{avg_ret:.2f}%**",
                f"**{total_time:.2f}** *(tổng)*",
                f"**{total_bytes / (1024 * 1024):.2f}** *(tổng)*",
            ]
        )
        + " |"
    )
    md_lines.extend(["", "## Ví dụ Term tiêu biểu theo Domain (15 terms)", ""])
    for r in rows:
        terms = ", ".join(f"`{t}`" for t in r.get("sample_terms", []))
        md_lines.append(f"- **`{r['domain']}`:** {terms}")

    summary = {
        "num_domains": len(rows),
        "total_docs": total_docs,
        "avg_unique_terms_before": round(avg_before, 2),
        "avg_unique_terms_after": round(avg_after, 2),
        "macro_retention_pct": round(avg_ret, 2),
        "total_index_time_sec": round(total_time, 3),
        "total_index_size_bytes": total_bytes,
        "domains": rows,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "bm25_term_stats.json"
    md_path = out_dir / "bm25_term_stats.md"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return {
        "json_path": str(json_path),
        "md_path": str(md_path),
        **summary,
    }
