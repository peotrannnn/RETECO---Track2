"""Centralized configuration for the RETECO Track 2 (RECOR) retrieval pipeline."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DOMAINS: tuple[str, ...] = (
    "biology",
    "drones",
    "earth_science",
    "economics",
    "hardware",
    "law",
    "medicalsciences",
    "politics",
    "psychology",
    "robotics",
    "sustainable_living",
)

REPRESENTATIVE_DOMAINS: tuple[str, ...] = ("drones", "law", "economics")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    env: str = "development"
    random_seed: int = 20270101

    # Directory layout
    project_root: Path = PROJECT_ROOT
    reteco_data_dir: Path = PROJECT_ROOT / "reteco_data"
    cranfield_data_dir: Path = PROJECT_ROOT / "cranfield_data"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    runs_dir: Path = PROJECT_ROOT / "runs"
    logs_dir: Path = PROJECT_ROOT / "logs"

    # Lexical BM25 parameters (matched to official_baseline.py defaults)
    bm25_k1: float = 0.9
    bm25_b: float = 0.4
    bm25_top_k: int = 1000

    # Dense embedding & FAISS IndexFlatIP parameters
    voyage_api_key: str | None = Field(default=None, alias="VOYAGE_API_KEY")
    dense_model_name: str = "voyage-4-large"
    dense_dim: int = 1024
    dense_batch_size: int = 64
    dense_max_batch_tokens: int = 90000
    dense_query_batch_size: int = 64
    dense_max_retries: int = 6
    dense_top_k: int = 1000

    # Query rewriting (Member 1 / Gemma 4 31B: 30 RPM, 16K TPM, 14.4K RPD)
    # `MINIMAL` outperforms `HIGH` on dense retrieval ablation (+0.022 Macro on hardware/robotics);
    # workers=4 & min_interval_sec=3.2 (~18.7 RPM) keep 2-shot recor-qr-v2 prompts within 16K TPM.
    google_api_key: str | None = Field(default=None, alias="GOOGLE_API_KEY")
    qr_model_name: str = "gemma-4-31b-it"
    qr_temperature: float = 0.0
    qr_max_output_tokens: int = 2048
    qr_thinking_level: str | None = "MINIMAL"  # MINIMAL or HIGH
    qr_include_thoughts: bool = True
    qr_timeout_sec: float | None = 60.0
    qr_max_retries: int = 10
    qr_max_workers: int = 4
    qr_min_interval_sec: float = 3.2

    # Weighted RRF Fusion parameters (tuned on RETECO train 11 domains with recor-qr-v2:
    # alpha=0.35, k_rrf=10 is #1 and tie-free on bm25_concat + dense_qr_v2)
    rrf_alpha: float = 0.35
    rrf_k: int = 10
    rrf_top_k: int = 1000

    # Cross-Encoder / LLM Reranker parameters (top_k=100 leverages Recall@100~94.5%,
    # max_length=1024 avoids truncating long passages; auto dtype picks float16 on T4,
    # bfloat16 on Ampere+)
    reranker_model_name: str = None
    rerank_top_k: int = 100
    rerank_batch_size: int = 64
    rerank_max_length: int = 2048
    rerank_device: str | None = None
    rerank_dtype: Literal["auto", "float16", "bfloat16", "float32"] = "auto"
    rerank_multi_gpu: bool = True
    rerank_trust_remote_code: bool = False
    rerank_instruct: str | None = None

    # Optional Remote HTTP Reranker API (Way A: test small subsets against Kaggle/remote GPU)
    rerank_api_url: str | None = None
    rerank_api_key: str | None = None
    rerank_api_batch_size: int = 256
    rerank_api_timeout_sec: float = 180.0
    rerank_api_max_retries: int = 4

    # Evaluation defaults
    eval_k_values: tuple[int, ...] = (1, 5, 10, 25, 50, 100)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="RETECO_",
        populate_by_name=True,
        extra="ignore",
    )

    @model_validator(mode="after")
    def _fallback_placeholder_keys_from_dotenv(self) -> Settings:
        """If OS env holds `.env.example` placeholders, prefer real keys in `.env`."""
        env_path = self.project_root / ".env"
        if not env_path.is_file():
            return self
        dotenv_map = dotenv_values(env_path)
        placeholders = {
            "voyage_api_key": ("VOYAGE_API_KEY", "your_voyage_api_key_here"),
            "google_api_key": ("GOOGLE_API_KEY", "your_google_ai_studio_api_key_here"),
        }
        for attr, (env_name, placeholder) in placeholders.items():
            current = (getattr(self, attr) or "").strip()
            file_val = (dotenv_map.get(env_name) or "").strip()
            if (not current or current == placeholder) and file_val and file_val != placeholder:
                setattr(self, attr, file_val)
        return self

    @property
    def is_production(self) -> bool:
        """Check if the application is running in production mode."""
        return self.env == "production"

    def track2_domain_dir(self, domain: str) -> Path:
        """Return the raw RETECO Track 2 data directory for a domain."""
        return self.reteco_data_dir / "track2_recor" / domain

    def index_dir(self, domain: str, kind: Literal["bm25", "dense"]) -> Path:
        """Return the cached index directory for a RETECO domain."""
        sub = "bm25_lucene" if kind == "bm25" else f"dense_{self.dense_model_name}"
        return self.artifacts_dir / "indexes" / domain / sub

    def query_cache_path(
        self, domain: str, split: str, query_mode: Literal["raw", "concat", "qr"]
    ) -> Path:
        """Return the JSONL query cache path for a domain, split, and query mode."""
        return self.artifacts_dir / "queries" / domain / f"{split}_{query_mode}.jsonl"

    def run_dir(self, run_id: str) -> Path:
        """Return the output directory for a run ID."""
        return self.runs_dir / run_id

    def domain_run_dir(self, run_id: str, domain: str) -> Path:
        """Return the per-domain run output directory."""
        return self.runs_dir / run_id / domain

    def experiments_log_path(self) -> Path:
        """Return the path to the reproducibility JSONL experiment log."""
        return self.logs_dir / "experiments.jsonl"


@lru_cache()
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
