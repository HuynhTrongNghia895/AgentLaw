from __future__ import annotations

import threading
import os
import time
from typing import Any

import numpy as np

try:
    # Import trong package (src.retrieval.*)
    from . import embedder
except ImportError:
    # Import top-level (src/retrieval thêm vào sys.path) - cho script/tests
    import embedder

# Ngưỡng abstention cho điểm rerank (cross-encoder BGE-Reranker-M3 trả
# điểm sigmoid 0..1, không cần normalize thêm). Default 0.5 - tune 1 lần
# trên bộ OOD (bước 6) nếu cần; giữ ngưỡng "tròn", không overfit test.
ABSTAIN_THRESHOLD = 0.5
RERANK_BATCH_SIZE = 16


_model_cache: dict[tuple[str, str, bool], Any] = {}
_inference_lock = threading.Lock()

def _settings() -> tuple[str, bool, int]:
    requested = os.getenv("LEXASK_RERANK_DEVICE", "auto").strip().lower()
    if requested not in {"auto", "cpu", "cuda:0"}:
        raise ValueError("LEXASK_RERANK_DEVICE must be auto, cpu or cuda:0")
    if requested != "cpu":
        import torch
        available = torch.cuda.is_available()
        if requested == "cuda:0" and not available:
            raise RuntimeError("CUDA requested but unavailable")
        device = "cuda:0" if available else "cpu"
    else:
        device = "cpu"
    precision = os.getenv("LEXASK_RERANK_FP16", "1" if device != "cpu" else "0")
    if precision not in {"0", "1"} or (device == "cpu" and precision == "1"):
        raise ValueError("Invalid reranker precision")
    batch = int(os.getenv("LEXASK_RERANK_BATCH_SIZE", "4" if device != "cpu" else str(RERANK_BATCH_SIZE)))
    if batch < 1:
        raise ValueError("Reranker batch size must be positive")
    return device, precision == "1", batch
_lock = threading.Lock()


def _load_reranker(model_name: str, settings=None) -> Any:
    """Load FlagReranker (BGE-Reranker-M3, zero-shot) một lần, cache."""
    device, fp16, _ = settings or _settings()
    key = (model_name, device, fp16)
    with _lock:
        if key in _model_cache:
            return _model_cache[key]
        try:
            from FlagEmbedding import FlagReranker
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Thiếu 'flagembedding'. Cài: "
                ".venv/Scripts/python -m pip install flagembedding"
            ) from exc
        model = FlagReranker(
            model_name,
            use_fp16=fp16,
            devices=[device],
        )
        _model_cache[key] = model
        return model


def get_reranker(
    model_name: str = embedder.reranker_model_id(),
) -> Any:
    """Trả reranker đã load (load 1 lần, dùng chung giữa các câu hỏi)."""
    return _load_reranker(model_name)


def rerank(
    query: str,
    candidates: list[dict[str, Any]],
    top_n: int,
    model: Any | None = None,
    model_name: str = embedder.reranker_model_id(),
) -> list[dict[str, Any]]:
    """Xếp lại `candidates` (list dict có key `text`) theo độ liên quan
    của `query`, trả về top_n.

    - Thêm field `score` = điểm cross-encoder (0..1) lên mỗi kết quả.
    - Giữ nguyên các field khác của kết quả.
    - Deterministic: cùng input -> cùng thứ tự (tie-break theo score rồi
      vị trí gốc).
    """
    if not candidates:
        return []

    runtime = None
    started = time.perf_counter()
    try:
        from agents.tracing import current_runtime_trace
        runtime = current_runtime_trace()
    except Exception:
        pass
    # Injected test models do not require Torch or hardware discovery.
    settings = _settings() if model is None else ("injected", False, RERANK_BATCH_SIZE)
    device, fp16, batch = settings
    texts = [c.get("text", "") for c in candidates]

    # FlagEmbedding (version mới): compute_score(sentence_pairs),
    # sentence_pairs = [(query, doc), ...]. Trả ndarray điểm (đã sigmoid).
    sentence_pairs = [(query, text) for text in texts]
    queued = time.perf_counter()
    wait_ms = load_ms = inference_ms = 0.0
    status = "ok"
    vram = {}
    try:
        with _inference_lock:
            wait_ms = (time.perf_counter() - queued) * 1000
            loading = time.perf_counter()
            m = model if model is not None else _load_reranker(model_name, settings)
            load_ms = (time.perf_counter() - loading) * 1000
            inference = time.perf_counter()
            raw = m.compute_score(sentence_pairs, batch_size=batch, normalize=True)
            if device == "cuda:0":
                import torch
                torch.cuda.synchronize()
                try:
                    vram = {"vram_allocated_bytes": torch.cuda.memory_allocated(),
                            "vram_reserved_bytes": torch.cuda.memory_reserved()}
                except (AttributeError, RuntimeError):
                    pass
            inference_ms = (time.perf_counter() - inference) * 1000
    except Exception:
        status = "error"
        raise
    finally:
        if runtime is not None:
            runtime.event("reranker", model=model_name, device=device, fp16=fp16,
                          batch_size=batch, candidate_count=len(candidates),
                          max_document_chars=max(map(len, texts), default=0),
                          queue_ms=round(wait_ms, 2), load_ms=round(load_ms, 2),
                          inference_ms=round(inference_ms, 2), status=status,
                          duration_ms=int((time.perf_counter()-started)*1000), **vram)
    scores = (
        list(np.asarray(raw).reshape(-1))
        if isinstance(raw, np.ndarray)
        else (list(raw) if isinstance(raw, (list, tuple)) else [float(raw)])
    )

    if len(scores) != len(candidates) or not np.isfinite(scores).all():
        raise ValueError("Invalid reranker score count or value")

    decorated = [
        {
            **c,
            "score": float(score),
            "rerank": True,
            "_orig_index": i,
        }
        for i, (c, score) in enumerate(zip(candidates, scores))
    ]
    # Sort: điểm giảm dần; tie-break theo vị trí gốc (deterministic).
    decorated.sort(key=lambda x: (-x["score"], x["_orig_index"]))
    for item in decorated:
        item.pop("_orig_index")
    return decorated[:top_n]


def rerank_for_search(
    query: str,
    candidates: list[dict[str, Any]],
    model: Any | None = None,
) -> list[dict[str, Any]]:
    """Adapter đúng ký hiệu `rerank_fn` mà VectorStore.search mong đợi:
    `rerank_fn(query, pool) -> list` (không truyền top_n). Trả về pool đã
    xếp hạng (vector_store tự cắt top_k)."""
    return rerank(
        query,
        candidates,
        top_n=len(candidates),
        model=model,
    )


def abstain(
    results: list[dict[str, Any]],
    threshold: float = ABSTAIN_THRESHOLD,
) -> bool:
    """Trả True nếu câu hỏi thiếu căn cứ (không trả lời được).

    Chỉ xét các kết quả đã rerank (có key `rerank`). Max điểm rerank
    < threshold -> abstain. Không có kết quả đã rerank -> abstain
    (an toàn: không bịa khi chưa xếp hạng)."""
    reranked = [r for r in results if r.get("rerank")]
    if not reranked:
        return True
    top = max(r.get("score", 0.0) for r in reranked)
    return top < threshold


__all__ = [
    "rerank",
    "rerank_for_search",
    "abstain",
    "get_reranker",
    "ABSTAIN_THRESHOLD",
]
