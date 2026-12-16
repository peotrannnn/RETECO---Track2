"""LLM-based conversational query rewriter using Google AI Studio Gemma 4."""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from tqdm import tqdm

from reteco.config import Settings, get_settings
from reteco.models import ProcessedQuery, QueryMode, Turn
from reteco.query_processing.base import BaseQueryProcessor


@dataclass(frozen=True)
class RewriteResult:
    """Structured output returned by an LLM query rewrite call."""

    text: str
    thoughts: str | None = None
    thoughts_token_count: int | None = None


RewriteFn = Callable[[str], str | RewriteResult]

PROMPT_VERSION = "recor-qr-v1"
DEFAULT_QR_PROMPT_TEMPLATE = """You are a search query rewriting assistant for multi-turn, reasoning-intensive conversational document retrieval in the "{domain}" domain.

Rewrite the current user query into a single, self-contained search query optimized for both lexical (BM25) and semantic (dense) passage retrieval.

Rules:
1. Resolve all pronouns, demonstratives, and elliptical references (e.g., "it", "this", "that approach", "the second case") using the conversation history.
2. Carry over essential entities, constraints, and technical context from prior turns.
3. Preserve exact domain terminology and briefly include canonical technical synonyms/concepts if the query uses colloquial wording, so relevant authoritative passages can be retrieved.
4. Do NOT answer the question, do NOT invent facts not implied by the dialogue, and do NOT add conversational filler.
5. Output ONLY the rewritten query as a single plain-text line (no quotes, no markdown, no explanation).

Conversation History:
{history}

Current Query:
{query}

Rewritten Query:"""

_MODEL_ALIASES: dict[str, str] = {
    "gemma-4": "gemma-4-31b-it",
}


def resolve_qr_model_name(model_name: str) -> str:
    """Resolve short aliases like `gemma-4` to official Google AI Studio IDs."""
    cleaned = model_name.strip()
    return _MODEL_ALIASES.get(cleaned, cleaned)


def format_rewrite_prompt(
    turn: Turn,
    domain: str,
    prompt_template: str = DEFAULT_QR_PROMPT_TEMPLATE,
) -> str:
    """Render the query rewriting prompt for a conversation turn."""
    hist = (turn.conversation_history or "").strip()
    if not hist or hist == "No previous conversation.":
        hist = "(No previous conversation.)"
    return prompt_template.format(
        domain=domain,
        history=hist,
        query=turn.query.strip(),
    )


def _clean_rewritten_text(raw_text: str) -> str:
    """Normalize LLM output to a single clean plain-text search query."""
    text = (raw_text or "").strip()
    if not text:
        return ""
    text = re.sub(r"^\s*Rewritten Query:\s*", "", text, flags=re.IGNORECASE)
    text = text.strip().strip("`").strip()
    if (text.startswith('"') and text.endswith('"')) or (
        text.startswith("'") and text.endswith("'")
    ):
        text = text[1:-1].strip()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _is_non_retryable_genai_error(exc: Exception) -> bool:
    """Return True for fatal client errors (bad key, bad model, permission denied)."""
    status_code = getattr(exc, "code", None)
    if isinstance(status_code, int) and status_code in (400, 401, 403, 404):
        return True
    msg = str(exc).upper()
    fatal_markers = (
        "API_KEY_INVALID",
        "INVALID_ARGUMENT",
        "PERMISSION_DENIED",
        "NOT_FOUND",
        "UNAUTHENTICATED",
    )
    return any(marker in msg for marker in fatal_markers)


def _extract_response_parts(resp: Any) -> RewriteResult:
    """Extract final query text, optional thinking summary, and thought token count."""
    thought_parts: list[str] = []
    answer_parts: list[str] = []

    candidates = getattr(resp, "candidates", None) or []
    first_content = getattr(candidates[0], "content", None) if candidates else None
    parts = getattr(first_content, "parts", None) or []

    if parts:
        for part in parts:
            part_text = getattr(part, "text", None)
            if not isinstance(part_text, str):
                continue
            if bool(getattr(part, "thought", False)):
                if part_text.strip():
                    thought_parts.append(part_text.strip())
            else:
                answer_parts.append(part_text)
        answer = "".join(answer_parts)
    else:
        answer = getattr(resp, "text", None) or ""

    thoughts = "\n".join(thought_parts) if thought_parts else None
    usage = getattr(resp, "usage_metadata", None)
    raw_thought_tokens = getattr(usage, "thoughts_token_count", None)
    thoughts_token_count = (
        raw_thought_tokens if isinstance(raw_thought_tokens, int) else None
    )
    return RewriteResult(
        text=answer,
        thoughts=thoughts,
        thoughts_token_count=thoughts_token_count,
    )


def _format_retry_error(exc: Exception, max_len: int = 180) -> str:
    """Summarize an API exception for concise retry warning logs."""
    msg = re.sub(r"\s+", " ", str(exc)).strip()
    if len(msg) > max_len:
        msg = msg[: max_len - 3] + "..."
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


def create_google_rewrite_fn(
    model_name: str,
    api_key: str | None = None,
    temperature: float = 0.0,
    max_output_tokens: int = 1024,
    thinking_level: str | None = "MINIMAL",
    include_thoughts: bool = False,
    seed: int | None = None,
    max_retries: int = 8,
    min_interval_sec: float = 0.0,
    timeout_sec: float | None = None,
) -> RewriteFn:
    """Create a retry-enabled Google GenAI rewrite function for Gemma 4."""
    try:
        from google import genai  # type: ignore[import-not-found]
        from google.genai import types  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "google-genai is required for LLM query rewriting. "
            "Install dependencies with `uv sync`."
        ) from exc

    resolved_key = (api_key or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not resolved_key or resolved_key == "your_google_ai_studio_api_key_here":
        raise ValueError(
            "GOOGLE_API_KEY is missing or still set to the placeholder in `.env`. "
            "Set a valid Google AI Studio API key in `.env`."
        )

    resolved_model = resolve_qr_model_name(model_name)
    client_kwargs: dict[str, Any] = {"api_key": resolved_key}
    if timeout_sec is not None and timeout_sec > 0:
        client_kwargs["http_options"] = types.HttpOptions(
            timeout=int(timeout_sec * 1000)
        )
    client = genai.Client(**client_kwargs)
    rate_lock = threading.Lock()
    last_call_ts = 0.0

    def _rewrite(prompt: str) -> str | RewriteResult:
        nonlocal last_call_ts
        last_err: Exception | None = None

        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }
        if thinking_level or include_thoughts:
            thinking_kwargs: dict[str, Any] = {}
            if thinking_level:
                thinking_kwargs["thinking_level"] = thinking_level
            if include_thoughts:
                thinking_kwargs["include_thoughts"] = True
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                **thinking_kwargs
            )
        if seed is not None:
            config_kwargs["seed"] = seed
        gen_config = types.GenerateContentConfig(**config_kwargs)

        for attempt in range(max_retries):
            if min_interval_sec > 0.0:
                with rate_lock:
                    elapsed = time.monotonic() - last_call_ts
                    if elapsed < min_interval_sec:
                        time.sleep(min_interval_sec - elapsed)
                    last_call_ts = time.monotonic()
            call_t0 = time.monotonic()
            try:
                resp = client.models.generate_content(
                    model=resolved_model,
                    contents=prompt,
                    config=gen_config,
                )
                extracted = _extract_response_parts(resp)
                return extracted if include_thoughts else extracted.text
            except Exception as exc:  # pragma: no cover - network retry path
                if _is_non_retryable_genai_error(exc):
                    raise
                last_err = exc
                call_elapsed = time.monotonic() - call_t0
                if attempt == max_retries - 1:
                    tqdm.write(
                        f"[qr][error] {resolved_model} attempt {attempt + 1}/{max_retries} "
                        f"failed after {call_elapsed:.1f}s: {_format_retry_error(exc)}"
                    )
                    break
                sleep_sec = min(60.0, (2.0**attempt) + random.uniform(0.5, 2.0))
                tqdm.write(
                    f"[qr][retry] {resolved_model} attempt {attempt + 1}/{max_retries} "
                    f"failed after {call_elapsed:.1f}s ({_format_retry_error(exc)}); "
                    f"retrying in {sleep_sec:.1f}s"
                )
                time.sleep(sleep_sec)

        raise RuntimeError(
            f"Google GenAI rewrite failed after {max_retries} attempts: {last_err}"
        ) from last_err

    return _rewrite


class LLMQueryRewriter(BaseQueryProcessor):
    """Conversational query rewriter (`(H_{<t}, q_t) -> q'_t`) backed by Gemma 4."""

    mode: QueryMode = "qr"

    def __init__(
        self,
        settings: Settings | None = None,
        rewrite_fn: RewriteFn | None = None,
        prompt_template: str = DEFAULT_QR_PROMPT_TEMPLATE,
        prompt_version: str = PROMPT_VERSION,
        model_name: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._rewrite_fn = rewrite_fn
        self.prompt_template = prompt_template
        self.prompt_version = prompt_version
        self.model_name = resolve_qr_model_name(
            model_name or self.settings.qr_model_name
        )
        self.api_date = datetime.now(timezone.utc).date().isoformat()

    def _get_rewrite_fn(self) -> RewriteFn:
        if self._rewrite_fn is None:
            self._rewrite_fn = create_google_rewrite_fn(
                model_name=self.model_name,
                api_key=self.settings.google_api_key,
                temperature=self.settings.qr_temperature,
                max_output_tokens=self.settings.qr_max_output_tokens,
                thinking_level=self.settings.qr_thinking_level,
                include_thoughts=self.settings.qr_include_thoughts,
                seed=self.settings.random_seed,
                max_retries=self.settings.qr_max_retries,
                min_interval_sec=self.settings.qr_min_interval_sec,
                timeout_sec=self.settings.qr_timeout_sec,
            )
        return self._rewrite_fn

    def process_turn(self, turn: Turn, domain: str, split: str) -> ProcessedQuery:
        """Rewrite a single conversation turn into a standalone retrieval query."""
        prompt = format_rewrite_prompt(
            turn=turn,
            domain=domain,
            prompt_template=self.prompt_template,
        )
        rewrite_fn = self._get_rewrite_fn()
        raw_result = rewrite_fn(prompt)
        if isinstance(raw_result, RewriteResult):
            raw_output = raw_result.text
            thoughts = raw_result.thoughts
            thoughts_token_count = raw_result.thoughts_token_count
        else:
            raw_output = raw_result
            thoughts = None
            thoughts_token_count = None
        cleaned = _clean_rewritten_text(raw_output)

        fallback = False
        if not cleaned:
            fallback = True
            cleaned = turn.query.strip()

        metadata: dict[str, Any] = {
            "model_name": self.model_name,
            "prompt_version": self.prompt_version,
            "temperature": self.settings.qr_temperature,
            "thinking_level": self.settings.qr_thinking_level,
            "include_thoughts": self.settings.qr_include_thoughts,
            "api_date": self.api_date,
            "fallback": fallback,
        }
        if thoughts is not None:
            metadata["thoughts"] = thoughts
        if thoughts_token_count is not None:
            metadata["thoughts_token_count"] = thoughts_token_count

        return ProcessedQuery(
            qid=turn.qid,
            domain=domain,
            split=split,
            query_mode=self.mode,
            text=cleaned,
            original_query=turn.query,
            turn_id=turn.turn_id,
            metadata=metadata,
        )

    def _load_checkpoint(self, ckpt_path: Path) -> dict[str, ProcessedQuery]:
        """Load any previously rewritten turns from an interrupted batch."""
        completed: dict[str, ProcessedQuery] = {}
        if not ckpt_path.is_file():
            return completed
        with ckpt_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                pq = ProcessedQuery.model_validate_json(line)
                completed[pq.qid] = pq
        return completed

    def process_batch(
        self, turns: list[Turn], domain: str, split: str
    ) -> list[ProcessedQuery]:
        """Rewrite a domain split with per-turn checkpointing and bounded concurrency."""
        if not turns:
            return []

        cache_path = self.settings.query_cache_path(domain, split, self.mode)
        ckpt_path = cache_path.with_suffix(".ckpt.jsonl")
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        completed = self._load_checkpoint(ckpt_path)

        pending = [t for t in turns if t.qid not in completed]
        # Keep injected mock `rewrite_fn` sequential for deterministic call ordering in tests
        use_workers = (
            1
            if self._rewrite_fn is None and self.settings.qr_max_workers <= 1
            else (1 if self._rewrite_fn is not None else max(1, self.settings.qr_max_workers))
        )

        # Initialize rewrite_fn before spawning threads so client creation is thread-safe
        if pending:
            self._get_rewrite_fn()

        write_lock = threading.Lock()
        with ckpt_path.open("a", encoding="utf-8") as ckpt_fh:
            if use_workers == 1:
                for turn in tqdm(
                    pending,
                    desc=f"  qr [{domain}/{split}]",
                    unit="turn",
                    leave=False,
                ):
                    pq = self.process_turn(turn, domain=domain, split=split)
                    completed[pq.qid] = pq
                    ckpt_fh.write(pq.model_dump_json() + "\n")
                    ckpt_fh.flush()
            else:
                with ThreadPoolExecutor(max_workers=use_workers) as pool:
                    futures = {
                        pool.submit(self.process_turn, turn, domain, split): turn
                        for turn in pending
                    }
                    for fut in tqdm(
                        as_completed(futures),
                        total=len(pending),
                        desc=f"  qr [{domain}/{split}]",
                        unit="turn",
                        leave=False,
                    ):
                        pq = fut.result()
                        with write_lock:
                            completed[pq.qid] = pq
                            ckpt_fh.write(pq.model_dump_json() + "\n")
                            ckpt_fh.flush()

        ordered = [completed[t.qid] for t in turns]
        if ckpt_path.is_file():
            ckpt_path.unlink()
        return ordered
