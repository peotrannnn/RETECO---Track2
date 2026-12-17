"""Standalone HTTP Reranker server for Kaggle 2x T4 / remote GPU (Way A).

Run on Kaggle (with GPU + Internet enabled), expose port 8000 via `cloudflared`
or `ngrok`, and point local RETECO CLI to the tunnel URL using `--api-url` or
`RETECO_RERANK_API_URL`.

Example Kaggle setup:
    pip install -q -U "sentence-transformers>=5.4.0" "transformers>=4.51.0" fastapi uvicorn
    python scripts/kaggle_rerank_server.py --model BAAI/bge-reranker-v2-m3 --port 8000
    # In a background cell / subprocess:
    # cloudflared tunnel --url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import gzip
import json
import time
from contextlib import asynccontextmanager
from typing import Any

import torch
from fastapi import FastAPI, Header, HTTPException, Request
from sentence_transformers import CrossEncoder
import uvicorn


def resolve_torch_dtype(dtype_spec: str) -> torch.dtype:
    """Choose `float16` on T4 (SM < 8.0), `bfloat16` on Ampere+ (SM >= 8.0), or explicit dtype."""
    normalized = (dtype_spec or "auto").strip().lower()
    explicit = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if normalized in explicit:
        return explicit[normalized]
    if not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _extract_instruct(payload: dict[str, Any], default_instruct: str | None) -> str | None:
    """Resolve optional per-request Instruct override (`instruct` / `Instruct` / `instruction`)."""
    raw: Any = None
    for key in ("instruct", "Instruct", "instruction"):
        if key in payload and payload[key] is not None:
            raw = payload[key]
            break
    if raw is None:
        return default_instruct
    if not isinstance(raw, str):
        raise HTTPException(status_code=422, detail="`instruct` must be a string.")
    cleaned = raw.strip()
    return cleaned if cleaned else default_instruct


def _extract_max_length(payload: dict[str, Any], default_max_length: int) -> int:
    """Resolve optional per-request max_length override."""
    raw = payload.get("max_length")
    if raw is None:
        return default_max_length
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise HTTPException(status_code=422, detail="`max_length` must be a positive integer.")
    return raw


def build_app(
    model_name: str,
    max_length: int = 1024,
    default_batch_size: int = 32,
    dtype_spec: str = "auto",
    multi_gpu: bool = True,
    trust_remote_code: bool = False,
    api_key: str | None = None,
    default_instruct: str | None = None,
) -> FastAPI:
    """Create FastAPI app hosting a CrossEncoder / CausalLM reranker across all visible GPUs."""
    state: dict[str, Any] = {
        "model": None,
        "pool": None,
        "devices": [],
        "dtype": None,
        "lock": asyncio.Lock(),
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        cuda_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        resolved_dtype = resolve_torch_dtype(dtype_spec)
        use_multi = multi_gpu and cuda_count > 1

        model_kwargs: dict[str, Any] = {"dtype": resolved_dtype}
        if resolved_dtype in (torch.float16, torch.bfloat16) and cuda_count > 0:
            model_kwargs["attn_implementation"] = "sdpa"

        init_device = "cpu" if use_multi else ("cuda:0" if cuda_count > 0 else "cpu")
        print(
            f"[server] Loading '{model_name}' (dtype={resolved_dtype}, "
            f"cuda_count={cuda_count}, multi_gpu={use_multi}, max_length={max_length})",
            flush=True,
        )
        model = CrossEncoder(
            model_name,
            max_length=max_length,
            device=init_device,
            trust_remote_code=trust_remote_code,
            model_kwargs=model_kwargs,
        )
        pool = None
        devices = [init_device]
        if use_multi:
            devices = [f"cuda:{i}" for i in range(cuda_count)]
            pool = model.start_multi_process_pool(target_devices=devices)

        state["model"] = model
        state["pool"] = pool
        state["devices"] = devices
        state["dtype"] = str(resolved_dtype)
        print(f"[server] Ready on devices={devices}", flush=True)
        try:
            yield
        finally:
            if state["model"] is not None and state["pool"] is not None:
                state["model"].stop_multi_process_pool(state["pool"])
            state["pool"] = None
            state["model"] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    app = FastAPI(title="RETECO Remote Reranker Server", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok" if state["model"] is not None else "loading",
            "model": model_name,
            "devices": state["devices"],
            "dtype": state["dtype"],
            "max_length": max_length,
            "default_instruct": default_instruct,
        }

    @app.post("/rerank")
    async def rerank(
        request: Request,
        authorization: str | None = Header(default=None),
        content_encoding: str | None = Header(default=None),
    ) -> dict[str, Any]:
        if api_key:
            expected = f"Bearer {api_key}"
            if authorization != expected:
                raise HTTPException(status_code=401, detail="Invalid or missing Bearer token")

        raw_body = await request.body()
        if content_encoding and "gzip" in content_encoding.lower():
            raw_body = gzip.decompress(raw_body)

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc

        req_model = payload.get("model")
        if req_model and req_model != model_name:
            raise HTTPException(
                status_code=400,
                detail=f"Model mismatch: server hosts '{model_name}', client requested '{req_model}'.",
            )

        pairs_raw = payload.get("pairs")
        if not isinstance(pairs_raw, list):
            raise HTTPException(status_code=422, detail="`pairs` must be a list of [query, doc].")
        if not pairs_raw:
            return {"scores": [], "model": model_name, "elapsed_sec": 0.0}

        pairs = [(str(item[0]), str(item[1])) for item in pairs_raw]
        batch_size = int(payload.get("batch_size") or default_batch_size)
        effective_instruct = _extract_instruct(payload, default_instruct)
        effective_max_length = _extract_max_length(payload, max_length)

        model = state["model"]
        pool = state["pool"]
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded yet")

        def _run_predict() -> list[float]:
            predict_kwargs: dict[str, Any] = {
                "batch_size": batch_size,
                "show_progress_bar": False,
                "convert_to_numpy": True,
            }
            if pool is not None:
                predict_kwargs["pool"] = pool
                predict_kwargs["chunk_size"] = max(batch_size * 4, 128)
            if effective_instruct is not None:
                predict_kwargs["prompt"] = effective_instruct
            if effective_max_length != max_length:
                predict_kwargs["processing_kwargs"] = {
                    "text": {"max_length": effective_max_length}
                }

            with torch.inference_mode():
                preds = model.predict(pairs, **predict_kwargs)
            return [float(x) for x in preds]

        t0 = time.perf_counter()
        async with state["lock"]:
            scores = await asyncio.to_thread(_run_predict)
        elapsed = round(time.perf_counter() - t0, 4)

        return {
            "scores": scores,
            "model": model_name,
            "instruct": effective_instruct,
            "max_length": effective_max_length,
            "elapsed_sec": elapsed,
        }

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Host a RETECO reranker HTTP API server.")
    parser.add_argument("--model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto"
    )
    parser.add_argument("--no-multi-gpu", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--instruct",
        default=None,
        help="Optional default Instruct string for instruction-aware rerankers (e.g. Qwen3-Reranker).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = build_app(
        model_name=args.model,
        max_length=args.max_length,
        default_batch_size=args.batch_size,
        dtype_spec=args.dtype,
        multi_gpu=not args.no_multi_gpu,
        trust_remote_code=args.trust_remote_code,
        api_key=args.api_key,
        default_instruct=args.instruct.strip() if args.instruct and args.instruct.strip() else None,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
