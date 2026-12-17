"""Cross-Encoder and LLM reranker operating on Top-K candidates from an existing TREC run.

Supports two execution modes:
- Way A (Remote API): Send candidate `(query, doc)` batches to a remote HTTP endpoint
  (e.g., Kaggle 2x T4 FastAPI server exposed over a tunnel) for fast small-scale testing.
- Way B (Direct GPU/CPU): Run `sentence-transformers` `CrossEncoder` locally or directly
  on Kaggle/A100 GPUs with automatic `float16` (T4) / `bfloat16` (Ampere+) selection and
  multi-GPU process pooling.
"""

from __future__ import annotations

import gc
import gzip
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from tqdm import tqdm

from reteco.config import Settings, get_settings
from reteco.evaluation.trec_io import read_trec_run, write_trec_run
from reteco.models import ScoredDoc

PairScoreFn = Callable[[list[tuple[str, str]]], list[float]]

_RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}


def load_corpus_subset(
    corpus_path: Path,
    needed_doc_ids: set[str],
    doc_key: str = "doc_id",
) -> dict[str, str]:
    """Stream `documents.jsonl` and keep only documents needed for reranking."""
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")
    if not needed_doc_ids:
        return {}

    subset: dict[str, str] = {}
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            doc_id = str(row[doc_key])
            if doc_id in needed_doc_ids:
                subset[doc_id] = row["content"]
                if len(subset) == len(needed_doc_ids):
                    break
    return subset


def resolve_torch_dtype(
    dtype_spec: str,
    torch_mod: Any,
    device: str | None = None,
) -> Any:
    """Resolve the safest high-throughput torch dtype for the target device.

    On `"auto"`, selects `bfloat16` only on Ampere+ CUDA GPUs (compute capability >= 8.0)
    where BF16 Tensor Cores exist; selects `float16` on Turing/Volta GPUs such as NVIDIA T4
    (SM 7.5), and `float32` on CPU.
    """
    normalized = (dtype_spec or "auto").strip().lower()
    explicit_map = {
        "float16": torch_mod.float16,
        "fp16": torch_mod.float16,
        "bfloat16": torch_mod.bfloat16,
        "bf16": torch_mod.bfloat16,
        "float32": torch_mod.float32,
        "fp32": torch_mod.float32,
    }
    if normalized in explicit_map:
        return explicit_map[normalized]
    if normalized != "auto":
        raise ValueError(
            f"Unsupported rerank_dtype '{dtype_spec}'. "
            "Expected one of: auto, float16, bfloat16, float32."
        )

    if (device and device.startswith("cpu")) or not torch_mod.cuda.is_available():
        return torch_mod.float32

    dev_idx = 0
    if device and device.startswith("cuda:"):
        try:
            dev_idx = int(device.split(":", 1)[1])
        except ValueError:
            dev_idx = 0

    major, _minor = torch_mod.cuda.get_device_capability(dev_idx)
    if major >= 8 and torch_mod.cuda.is_bf16_supported():
        return torch_mod.bfloat16
    return torch_mod.float16


def _normalize_rerank_endpoint(api_url: str) -> str:
    """Normalize base URL or `/rerank` endpoint URL."""
    cleaned = api_url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("rerank_api_url must not be empty.")
    if cleaned.endswith("/rerank"):
        return cleaned
    return f"{cleaned}/rerank"


def create_remote_reranker_score_fn(
    api_url: str,
    model_name: str | None = None,
    api_key: str | None = None,
    max_length: int = 1024,
    batch_size: int = 32,
    instruct: str | None = None,
    timeout_sec: float = 180.0,
    max_retries: int = 4,
) -> tuple[PairScoreFn, Callable[[], None]]:
    """Create a remote HTTP client scorer (Way A) with gzip compression and retries."""
    endpoint = _normalize_rerank_endpoint(api_url)
    cleaned_instruct = instruct.strip() if instruct and instruct.strip() else None

    def _score(pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []

        payload: dict[str, Any] = {
            "pairs": [[q, d] for q, d in pairs],
            "max_length": max_length,
            "batch_size": batch_size,
        }
        if model_name:
            payload["model"] = model_name
        if cleaned_instruct is not None:
            payload["instruct"] = cleaned_instruct

        body = gzip.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        headers = {
            "Content-Type": "application/json",
            "Content-Encoding": "gzip",
            "Accept": "application/json",
            "User-Agent": "reteco-reranker-client/1.0",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            req = urllib.request.Request(
                endpoint,
                data=body,
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    raw = resp.read().decode("utf-8")
                data = json.loads(raw)
                scores = data.get("scores")
                if not isinstance(scores, list) or len(scores) != len(pairs):
                    raise RuntimeError(
                        f"Remote reranker at {endpoint} returned invalid scores "
                        f"(expected {len(pairs)}, got {type(scores).__name__})."
                    )
                return [float(s) for s in scores]
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
                if exc.code not in _RETRYABLE_HTTP_CODES or attempt >= max_retries:
                    raise RuntimeError(
                        f"Remote reranker HTTP {exc.code} from {endpoint}: {err_body}"
                    ) from exc
                last_exc = exc
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                if attempt >= max_retries:
                    raise RuntimeError(
                        f"Remote reranker request failed after {max_retries + 1} attempts "
                        f"({endpoint}): {exc}"
                    ) from exc
                last_exc = exc

            backoff = min(2**attempt, 16)
            time.sleep(backoff)

        raise RuntimeError(f"Remote reranker failed ({endpoint}): {last_exc}")

    def _cleanup() -> None:
        return None

    return _score, _cleanup


def create_cross_encoder_score_fn(
    model_name: str,
    max_length: int = 1024,
    batch_size: int = 32,
    device: str | None = None,
    dtype: str = "auto",
    multi_gpu: bool = True,
    trust_remote_code: bool = False,
    instruct: str | None = None,
) -> tuple[PairScoreFn, Callable[[], None]]:
    """Initialize a Sentence-Transformers CrossEncoder scorer (single or multi-GPU)."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "torch is required for Cross-Encoder reranking. Install with `uv sync`."
        ) from exc

    try:
        from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is required for Cross-Encoder reranking. "
            "Install dependencies with `uv sync`."
        ) from exc

    cuda_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    use_multi_gpu = (
        multi_gpu
        and cuda_count > 1
        and (device is None or device.strip().lower() == "cuda")
    )

    resolved_device = device or ("cuda" if cuda_count > 0 else "cpu")
    resolved_dtype = resolve_torch_dtype(
        dtype_spec=dtype,
        torch_mod=torch,
        device="cuda:0" if use_multi_gpu else resolved_device,
    )

    model_kwargs: dict[str, Any] = {"dtype": resolved_dtype}
    if resolved_dtype in (torch.float16, torch.bfloat16) and cuda_count > 0:
        model_kwargs["attn_implementation"] = "sdpa"

    init_device = "cpu" if use_multi_gpu else resolved_device
    model: Any = CrossEncoder(
        model_name,
        max_length=max_length,
        device=init_device,
        trust_remote_code=trust_remote_code,
        model_kwargs=model_kwargs,
    )

    pool: dict[str, Any] | None = None
    if use_multi_gpu:
        target_devices = [f"cuda:{idx}" for idx in range(cuda_count)]
        pool = model.start_multi_process_pool(target_devices=target_devices)

    cleaned_instruct = instruct.strip() if instruct and instruct.strip() else None

    def _score(pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        predict_kwargs: dict[str, Any] = {
            "batch_size": batch_size,
            "show_progress_bar": False,
            "convert_to_numpy": True,
        }
        if pool is not None:
            predict_kwargs["pool"] = pool
            predict_kwargs["chunk_size"] = max(batch_size * 4, 128)
        if cleaned_instruct is not None:
            predict_kwargs["prompt"] = cleaned_instruct
        with torch.inference_mode():
            preds = model.predict(pairs, **predict_kwargs)
        return [float(x) for x in preds]

    def _cleanup() -> None:
        nonlocal model, pool
        if model is not None and pool is not None:
            model.stop_multi_process_pool(pool)
        pool = None
        model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return _score, _cleanup


class CrossEncoderReranker:
    """Reranks Top-K candidates per query from an existing run via local GPU or remote API."""

    def __init__(
        self,
        settings: Settings | None = None,
        model_name: str | None = None,
        score_fn: PairScoreFn | None = None,
        batch_size: int | None = None,
        max_length: int | None = None,
        device: str | None = None,
        dtype: str | None = None,
        multi_gpu: bool | None = None,
        trust_remote_code: bool | None = None,
        api_url: str | None = None,
        api_key: str | None = None,
        api_batch_size: int | None = None,
        instruct: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_name = model_name or self.settings.reranker_model_name
        self.batch_size = batch_size or self.settings.rerank_batch_size
        self.max_length = max_length or self.settings.rerank_max_length
        self.device = device if device is not None else self.settings.rerank_device
        self.dtype = dtype or self.settings.rerank_dtype
        self.multi_gpu = (
            multi_gpu if multi_gpu is not None else self.settings.rerank_multi_gpu
        )
        self.trust_remote_code = (
            trust_remote_code
            if trust_remote_code is not None
            else self.settings.rerank_trust_remote_code
        )
        self.api_url = api_url if api_url is not None else self.settings.rerank_api_url
        self.api_key = api_key if api_key is not None else self.settings.rerank_api_key
        self.api_batch_size = api_batch_size or self.settings.rerank_api_batch_size
        raw_instruct = instruct if instruct is not None else self.settings.rerank_instruct
        self.instruct = (
            raw_instruct.strip() if raw_instruct and raw_instruct.strip() else None
        )

        self._score_fn = score_fn
        self._has_injected_score_fn = score_fn is not None
        self._cleanup_fn: Callable[[], None] | None = None

    def _get_score_fn(self) -> PairScoreFn:
        if self._score_fn is None:
            if self.api_url:
                self._score_fn, self._cleanup_fn = create_remote_reranker_score_fn(
                    api_url=self.api_url,
                    model_name=self.model_name,
                    api_key=self.api_key,
                    max_length=self.max_length,
                    batch_size=self.batch_size,
                    instruct=self.instruct,
                    timeout_sec=self.settings.rerank_api_timeout_sec,
                    max_retries=self.settings.rerank_api_max_retries,
                )
            else:
                self._score_fn, self._cleanup_fn = create_cross_encoder_score_fn(
                    model_name=self.model_name,
                    max_length=self.max_length,
                    batch_size=self.batch_size,
                    device=self.device,
                    dtype=self.dtype,
                    multi_gpu=self.multi_gpu,
                    trust_remote_code=self.trust_remote_code,
                    instruct=self.instruct,
                )
        return self._score_fn

    def _resolve_outer_chunk_size(self) -> int:
        """Choose outer chunk size suited to the active scoring backend."""
        if self._has_injected_score_fn:
            return self.batch_size
        if self.api_url:
            return self.api_batch_size
        if self.multi_gpu:
            return max(self.batch_size * 16, 512)
        return max(self.batch_size * 8, 256)

    def rerank_run(
        self,
        run_results: dict[str, list[ScoredDoc]],
        queries_by_qid: dict[str, str],
        docs_by_id: dict[str, str],
        run_id: str,
        top_k: int = 50,
        keep_tail: bool = True,
    ) -> dict[str, list[ScoredDoc]]:
        """Rerank Top-K candidates per query and preserve monotonic tail if requested."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        score_fn = self._get_score_fn()
        chunk_size = self._resolve_outer_chunk_size()
        reranked: dict[str, list[ScoredDoc]] = {}

        # Flatten Top-K pairs across queries for efficient batched GPU / API scoring
        flat_pairs: list[tuple[str, str]] = []
        slice_spans: list[tuple[str, int, int, list[ScoredDoc], list[ScoredDoc]]] = []

        for qid, candidates in run_results.items():
            if qid not in queries_by_qid:
                raise KeyError(f"Query text missing for qid '{qid}' during reranking.")
            query_text = queries_by_qid[qid]
            head = candidates[:top_k]
            tail = candidates[top_k:] if keep_tail else []

            start = len(flat_pairs)
            valid_head: list[ScoredDoc] = []
            for cand in head:
                doc_text = docs_by_id.get(cand.doc_id)
                if doc_text is None:
                    raise KeyError(
                        f"Document content missing for doc_id '{cand.doc_id}' (qid='{qid}')."
                    )
                flat_pairs.append((query_text, doc_text))
                valid_head.append(cand)
            end = len(flat_pairs)
            slice_spans.append((qid, start, end, valid_head, tail))

        all_scores: list[float] = []
        desc = "  remote rerank" if self.api_url else "  cross-encoder rerank"
        for start in tqdm(
            range(0, len(flat_pairs), chunk_size),
            desc=desc,
            unit="chunk",
            leave=False,
        ):
            batch_pairs = flat_pairs[start : start + chunk_size]
            all_scores.extend(score_fn(batch_pairs))

        for qid, start, end, head_docs, tail_docs in slice_spans:
            head_scores = all_scores[start:end]
            scored_head = [
                (cand.doc_id, float(score))
                for cand, score in zip(head_docs, head_scores)
            ]
            scored_head.sort(key=lambda x: (-x[1], x[0]))

            combined: list[tuple[str, float]] = list(scored_head)
            if tail_docs:
                min_head_score = min((s for _, s in scored_head), default=0.0)
                seen = {doc_id for doc_id, _ in scored_head}
                offset = 0
                for cand in tail_docs:
                    if cand.doc_id in seen:
                        continue
                    seen.add(cand.doc_id)
                    offset += 1
                    # Keep original tail order strictly below every reranked Top-K score
                    combined.append((cand.doc_id, min_head_score - 1.0 - offset * 1e-4))

            reranked[qid] = [
                ScoredDoc(
                    qid=qid,
                    doc_id=doc_id,
                    rank=rank,
                    score=score,
                    run_id=run_id,
                )
                for rank, (doc_id, score) in enumerate(combined, start=1)
            ]

        return reranked

    def rerank_trec_file(
        self,
        in_run_path: Path,
        out_run_path: Path,
        queries_by_qid: dict[str, str],
        corpus_path: Path,
        run_id: str,
        top_k: int = 50,
        doc_key: str = "doc_id",
        keep_tail: bool = True,
    ) -> Path:
        """Read an existing `run.trec`, rerank Top-K candidates, and write new TREC run."""
        if not in_run_path.is_file():
            raise FileNotFoundError(f"Input run.trec not found: {in_run_path}")

        run_results = read_trec_run(in_run_path)
        needed_doc_ids = {
            cand.doc_id
            for candidates in run_results.values()
            for cand in candidates[:top_k]
        }
        docs_by_id = load_corpus_subset(
            corpus_path=corpus_path,
            needed_doc_ids=needed_doc_ids,
            doc_key=doc_key,
        )
        reranked = self.rerank_run(
            run_results=run_results,
            queries_by_qid=queries_by_qid,
            docs_by_id=docs_by_id,
            run_id=run_id,
            top_k=top_k,
            keep_tail=keep_tail,
        )
        return write_trec_run(out_run_path, reranked, run_id=run_id)

    def close(self) -> None:
        """Release Cross-Encoder model and CUDA memory."""
        if self._cleanup_fn is not None:
            self._cleanup_fn()
            self._cleanup_fn = None
        gc.collect()
