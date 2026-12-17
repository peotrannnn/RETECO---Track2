"""Create a minimal compressed bundle for Kaggle offline reranking (Way B).

Packs only the files needed for `scripts/kaggle_rerank_offline.py`:
- `reteco_data/track2_recor/<domain>/documents.jsonl`
- `artifacts/queries/<domain>/<split>_<query_mode>.jsonl`
- `runs/<source_run>/<domain>/run.trec`
- Optionally `cranfield_data/{documents.jsonl,queries.jsonl}` + `runs/cranfield/<cranfield_run>/run.trec`
- `scripts/kaggle_rerank_offline.py`
"""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

from reteco.config import get_settings
from reteco.data_loader import resolve_domains


def build_bundle(
    run_id: str,
    split: str = "dev",
    query_mode: str = "qr",
    domain_arg: str = "all",
    out_path: Path | None = None,
    cranfield_run: str | None = None,
) -> Path:
    settings = get_settings()
    root = settings.project_root
    domains = resolve_domains(domain_arg)
    target = out_path or (
        settings.artifacts_dir / f"kaggle_bundle_{run_id}_{split}_{query_mode}.tar.gz"
    )
    target.parent.mkdir(parents=True, exist_ok=True)

    files_to_add: list[Path] = []
    offline_script = root / "scripts" / "kaggle_rerank_offline.py"
    if offline_script.is_file():
        files_to_add.append(offline_script)

    for domain in domains:
        doc_path = settings.track2_domain_dir(domain) / "documents.jsonl"
        q_path = settings.query_cache_path(domain, split, query_mode)  # type: ignore[arg-type]
        run_path = settings.domain_run_dir(run_id, domain) / "run.trec"
        for p in (doc_path, q_path, run_path):
            if not p.is_file():
                raise FileNotFoundError(f"Required bundle file missing: {p}")
            files_to_add.append(p)

    if cranfield_run:
        for p in (
            settings.cranfield_data_dir / "documents.jsonl",
            settings.cranfield_data_dir / "queries.jsonl",
            settings.runs_dir / "cranfield" / cranfield_run / "run.trec",
        ):
            if not p.is_file():
                raise FileNotFoundError(f"Required Cranfield bundle file missing: {p}")
            files_to_add.append(p)

    with tarfile.open(target, "w:gz") as tar:
        for p in files_to_add:
            tar.add(p, arcname=str(p.relative_to(root)))

    size_mb = target.stat().st_size / (1024 * 1024)
    print(f"[bundle] Created {target} ({len(files_to_add)} files, {size_mb:.1f} MB)")
    return target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Package minimal Kaggle Way B rerank bundle.")
    parser.add_argument("--run", required=True, help="Source RETECO run_id")
    parser.add_argument("--split", choices=["train", "dev"], default="dev")
    parser.add_argument("--query-mode", choices=["raw", "concat", "qr"], default="qr")
    parser.add_argument("--domain", default="all")
    parser.add_argument("--cranfield-run", default=None)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_bundle(
        run_id=args.run,
        split=args.split,
        query_mode=args.query_mode,
        domain_arg=args.domain,
        out_path=args.out,
        cranfield_run=args.cranfield_run,
    )


if __name__ == "__main__":
    main()
