"""Structured JSONL experiment logger for reproducibility (`logs/experiments.jsonl`)."""

from __future__ import annotations

from pathlib import Path

from reteco.config import Settings, get_settings
from reteco.models import ExperimentRecord


def log_experiment(
    record: ExperimentRecord,
    settings: Settings | None = None,
) -> Path:
    """Append a structured ExperimentRecord line to `logs/experiments.jsonl`."""
    cfg = settings or get_settings()
    log_path = cfg.experiments_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")
    return log_path
