"""TraceRecorder + TracedLLM (Giai đoạn 2) — quan sát pipeline thật.

Nguyên tắc thiết kế (đã duyệt):
- Tracing phải quan sát lần gọi LLM THẬT (Qwen/ollama), KHÔNG tạo thêm
  LLM call chỉ để ghi log.
- Lỗi của recorder không được lan ra pipeline, không che exception LLM.
- Khi `tracer=None` (mặc định), không tạo wrapper, không phát span,
  zero overhead — pipeline chạy y hệt trước khi có tracing.

5 trạng thái SPAN (không gộp):
- OK          : layer chạy, có kết quả (≠ rỗng).
- SKIPPED     : chủ động không chạy (có lý do ghi rõ).
- EMPTY       : chạy thật, kết quả = 0 (không lỗi).
- FAILED      : chạy và bị lỗi thật (exception) hoặc bị chặn.
- INSUFFICIENT: chạy OK nhưng bằng chứng chưa đủ để trả (riêng coverage).

Không thay đổi prompt, thứ tự gọi, số lần gọi LLM hay logic nghiệp vụ
khi tracing bật.
"""

from __future__ import annotations

import contextvars
import itertools
import threading
import time
from dataclasses import dataclass, field
from typing import Any


# Per-request context; safe across concurrent threads/tasks without global mutable state.
_active_runtime: contextvars.ContextVar["RuntimeTrace | None"] = contextvars.ContextVar(
    "agentlaw_runtime_trace", default=None
)


_stage_path: contextvars.ContextVar[tuple[int, ...]] = contextvars.ContextVar(
    "lexask_stage_path", default=()
)
_stage_ids = itertools.count(1)


def set_runtime_trace(trace: "RuntimeTrace | None") -> contextvars.Token:
    return _active_runtime.set(trace)


def reset_runtime_trace(token: contextvars.Token) -> None:
    _active_runtime.reset(token)


def current_runtime_trace() -> "RuntimeTrace | None":
    return _active_runtime.get()


@dataclass
class RuntimeTrace:
    request_id: str
    started_at: float = field(default_factory=time.perf_counter)
    events: list[dict[str, Any]] = field(default_factory=list)

    def event(self, kind: str, **data: Any) -> None:
        # Only metadata/counters: callers must not pass question, prompt, response, or secrets.
        try:
            self.events.append({
                "kind": kind,
                "request_id": self.request_id,
                "thread_id": threading.get_ident(),
                "stage_path": list(_stage_path.get()),
                "at_ms": round((time.perf_counter() - self.started_at) * 1000, 3),
                "duration_ms": data.pop("duration_ms", None),
                **data,
            })
        except Exception:
            pass

    def debug_event(self, kind: str, **data: Any) -> None:
        """Opt-in request-local diagnostic payload; never include credentials/headers."""
        import re
        def clean(value):
            if isinstance(value, dict):
                return {k: clean(v) for k, v in value.items()
                        if str(k).lower() not in {"api_key", "authorization", "password", "token", "headers"}}
            if isinstance(value, (list, tuple)):
                return [clean(v) for v in value]
            if isinstance(value, str):
                return re.sub(r"(?i)Bearer\s+[A-Za-z0-9._~-]+|sk-[A-Za-z0-9_-]{12,}", "[REDACTED]", value)
            return value
        try:
            self.event(kind, **clean(data))
        except Exception:
            pass

    def hardware_snapshot(self, phase: str) -> None:
        """Optional measurements; never import torch just to collect statistics."""
        import os
        import sys
        data = {"phase": phase, "logical_cpu_count": os.cpu_count(), "process_cpu_seconds": time.process_time()}
        try:
            import psutil
            proc = psutil.Process()
            data.update(rss_bytes=proc.memory_info().rss, system_ram_used_bytes=psutil.virtual_memory().used)
        except (ImportError, OSError, RuntimeError):
            data["ram_measurement"] = "unavailable"
        try:
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized():
                data.update(vram_allocated_bytes=torch.cuda.memory_allocated(), vram_reserved_bytes=torch.cuda.memory_reserved())
        except (AttributeError, RuntimeError):
            pass
        self.event("hardware_snapshot", **data)

    def summary(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "total_ms": int((time.perf_counter() - self.started_at) * 1000),
            "events": list(self.events),
        }


# Atomic sub-operation events whose durations are already recorded by lower
# modules (Reranker, Neo4jClient, GraphitiBridge, llm, WebSearchAgent). A
# stage that WRAPS these calls uses the union of descendant operation intervals,
# rather than summing overlapping work. Parent paths propagate through to_thread.
_CHILD_KINDS = {"reranker", "neo4j_query", "graphiti_search", "llm_provider", "web_run"}


class RuntimeStage:
    """Inclusive timing boundary for a pipeline stage.

    Emits one event on exit with:
    - inclusive_ms : total wall time of the stage (includes wrapped child calls)
    - exclusive_ms : inclusive minus the durations of child sub-operations
                     recorded inside the window (avoids double counting)
    - status : ok / error / skipped (skipped when caller raises StageSkip)
    """

    def __init__(self, kind: str, **data: Any) -> None:
        self.kind, self.data = kind, data
        self.started = time.perf_counter()
        trace = current_runtime_trace()
        self._trace = trace
        self._baseline = len(trace.events) if trace is not None else 0
        self._stage_id = next(_stage_ids)
        self._path_token = None
        self._skip = False

    def skip(self, status: str = "skipped", reason: str = "") -> None:
        self._skip = True
        self.data.setdefault("status", status)
        if reason:
            self.data.setdefault("reason", reason)

    def _child_ms(self) -> int:
        if self._trace is None:
            return 0
        lo = (self.started - self._trace.started_at) * 1000
        hi = (time.perf_counter() - self._trace.started_at) * 1000
        intervals = []
        for ev in self._trace.events[self._baseline:]:
            if ev.get("kind") not in _CHILD_KINDS or self._stage_id not in ev.get("stage_path", []):
                continue
            end = min(float(ev.get("at_ms", hi)), hi)
            start = max(lo, float(ev.get("at_ms", hi)) - float(ev.get("duration_ms") or 0))
            if end > start:
                intervals.append((start, end))
        total = 0.0
        right = lo
        for start, end in sorted(intervals):
            if end > right:
                total += end - max(start, right)
                right = end
        return int(total)

    def __enter__(self) -> "RuntimeStage":
        if self._trace is not None:
            self._path_token = _stage_path.set((*_stage_path.get(), self._stage_id))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        inclusive = int((time.perf_counter() - self.started) * 1000)
        exclusive = max(0, inclusive - self._child_ms())
        status = "error" if exc_type else ("skipped" if self._skip else "ok")
        payload = dict(self.data)
        payload.setdefault("measurement", "inclusive")
        payload.setdefault("status", status)
        payload["inclusive_ms"] = inclusive
        payload["exclusive_ms"] = exclusive
        payload["exclusive_scope"] = "wall_time_minus_union_of_descendant_operations"
        payload["stage_id"] = self._stage_id
        trace = current_runtime_trace()
        try:
            if trace is not None:
                trace.event(self.kind, **payload)
        finally:
            if self._path_token is not None:
                _stage_path.reset(self._path_token)

from .llm import BaseLLM

# 5 trạng thái span (không gộp).
OK = "OK"
SKIPPED = "SKIPPED"
EMPTY = "EMPTY"
FAILED = "FAILED"
INSUFFICIENT = "INSUFFICIENT"


@dataclass
class LLMCall:
    """1 lần gọi LLM (thành công hoặc thất bại) được quan sát."""

    purpose: str
    in_chars: int
    out_chars: int = 0
    duration_ms: int = 0
    status: str = "ok"          # "ok" | "error"
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "purpose": self.purpose,
            "in_chars": self.in_chars,
            "out_chars": self.out_chars,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "error": self.error,
        }


@dataclass
class Span:
    """1 tầng pipeline (1 intent). State ∈ {OK,SKIPPED,EMPTY,FAILED,INSUFFICIENT}."""

    layer: str
    intent: str | None = None
    turn: int = 0
    state: str = OK
    reason: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    duration_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "intent": self.intent,
            "turn": self.turn,
            "state": self.state,
            "reason": self.reason,
            "data": self.data,
            "duration_ms": self.duration_ms,
        }


_seq = itertools.count(1)


class TraceRecorder:
    """Ghi spans + LLM calls theo trace_id xuyên suốt các lượt (multi-turn).

    Tạo 1 lần mỗi scenario/conversation; ID giữ nguyên qua các lượt
    clarification (không tạo ID mới mỗi `.run()`, không dùng chung giữa
    các scenario).
    """

    def __init__(self, trace_id: str | None = None, purpose: str = "agent") -> None:
        if trace_id is None:
            trace_id = f"trc_{int(time.time() * 1000)}_{next(_seq)}"
        self.trace_id = trace_id
        self.purpose = purpose
        self.spans: list[Span] = []
        self.llm_calls: list[LLMCall] = []
        self.errors: list[str] = []      # lỗi nội bộ của recorder (không lan ra)
        self._turn = 0
        self._intent: str | None = None

    # -- Lifecycle (multi-turn) --------------------------------------

    def start_turn(self, turn: int) -> None:
        """Đánh dấu lượt hội thoại; span kế thừa turn này."""
        self._turn = turn

    def set_intent(self, intent: str | None) -> None:
        """Span thuộc intent nào (None = pipeline chung, không phải intent con)."""
        self._intent = intent

    # -- Ghi span ------------------------------------------------------

    def emit(
        self,
        layer: str,
        state: str = OK,
        reason: str = "",
        data: dict[str, Any] | None = None,
        duration_ms: int = 0,
    ) -> None:
        """Phát 1 span. LỖI CỦA RECORDER (nếu có) được nuốt riêng,
        KHÔNG lan ra pipeline (yêu cầu #5)."""
        try:
            self.spans.append(Span(
                layer=layer,
                intent=self._intent,
                turn=self._turn,
                state=state,
                reason=reason,
                data=data or {},
                duration_ms=duration_ms,
            ))
        except Exception as exc:  # noqa: BLE001 — không bao giờ phá pipeline
            self.errors.append(f"span {layer}: {exc}")

    # -- Kết xuất ------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        by_layer: dict[str, list[dict[str, Any]]] = {}
        for s in self.spans:
            d = s.to_dict()
            by_layer.setdefault(s.layer, []).append(d)
        return {
            "trace_id": self.trace_id,
            "n_turns": self._turn + 1 if self._turn >= 0 else 0,
            "n_llm_calls": len(self.llm_calls),
            "n_spans": len(self.spans),
            "recorder_errors": list(self.errors),
            "llm_calls": [c.to_dict() for c in self.llm_calls],
            "spans_by_layer": by_layer,
        }


class TracedLLM(BaseLLM):
    """Bọc `BaseLLM` để ghi lại MỌI lần gọi thật (thành công + thất bại).

    - Forward ĐỦ interface BaseLLM: `available()`, `complete()`, class
      attr `name` (decomposer nhận diện stub qua `llm.name in ("none","")`),
      và `active_backend()` (nếu inner có).
    - Không sửa prompt, không đổi kết quả: `complete()` gọi inner, log,
      trả nguyên giá trị inner.
    - Inner LỖI: ghi 1 LLMCall (status="error") rồi **nâng exception
      NGUYÊN** — không che, không nuốt.
    - Lỗi recorder không làm thay đổi kết quả hay che lỗi LLM.
    """

    def __init__(self, inner: BaseLLM, recorder: TraceRecorder,
                 purpose: str = "llm") -> None:
        self._inner = inner
        self._rec = recorder
        self._purpose = purpose
        self._purpose_override: str | None = None
        # Forward attribute (không hardcode "base"): rewriter check
        # `llm.name in ("none","")` với NoLLM — phải giữ đúng giá trị inner.
        self.name = getattr(inner, "name", "traced")  # type: ignore[assignment]

    # -- Interface BaseLLM (forward đầy đủ) ----------------------------

    def available(self) -> bool:
        return self._inner.available()

    def active_backend(self) -> Any:  # type: ignore[no-redef]
        """Forward CHỈ khi inner có (FallbackLLM). Backend đơn (OllamaLLM,
        GeminiLLM, stub) KHÔNG có method này -> không được hardcode forward
        (bug audit P-A: forward vô điều kiện sẽ AttributeError khi gọi)."""
        fn = getattr(self._inner, "active_backend", None)
        if fn is None:
            raise AttributeError(
                f"inner LLM {type(self._inner).__name__} không có "
                "active_backend() (chỉ FallbackLLM có)"
            )
        return fn()

    def set_purpose(self, purpose: str) -> None:
        """Override no-op của BaseLLM: nhớ nhãn cho LLM call kế tiếp
        (mặc định "llm"). Không ảnh hưởng pipeline (tracer-only)."""
        self._purpose_override = purpose
        inner_setter = getattr(self._inner, "set_purpose", None)
        if callable(inner_setter):
            try:
                inner_setter(purpose)
            except Exception:
                pass

    def complete(self, prompt: str) -> str:
        rec = self._rec
        t0 = time.perf_counter()
        runtime = current_runtime_trace()
        provider = getattr(self._inner, "name", type(self._inner).__name__)
        model = getattr(self._inner, "model", None)
        if runtime is not None:
            runtime.event("llm_start", provider=provider, model=model, purpose=getattr(self, "_purpose_override", None) or self._purpose)
        purpose = getattr(self, "_purpose_override", None) or self._purpose
        self._purpose_override = None  # reset sau khi đọc (không rò rỉ sang call sau)
        try:
            out = self._inner.complete(prompt)
        except Exception as exc:
            # Ghi thất bại (nếu được) rồi NÂNG exception NGUYÊN — không che.
            try:
                rec.llm_calls.append(LLMCall(
                    purpose=purpose,
                    in_chars=len(prompt or ""),
                    out_chars=0,
                    duration_ms=int((time.perf_counter() - t0) * 1000),
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                ))
            except Exception as rec_exc:  # noqa: BLE001
                rec.errors.append(f"llm log: {rec_exc}")
            if runtime is not None:
                runtime.event("llm_end", provider=provider, model=model,
                              purpose=purpose, duration_ms=int((time.perf_counter() - t0) * 1000),
                              status="error", retry_count=0)
            raise
        try:
            rec.llm_calls.append(LLMCall(
                purpose=purpose,
                in_chars=len(prompt or ""),
                out_chars=len(out or ""),
                duration_ms=int((time.perf_counter() - t0) * 1000),
                status="ok",
            ))
        except Exception as rec_exc:  # noqa: BLE001 — lỗi recorder không
            # lan ra, không đổi kết quả, không che lỗi LLM.
            rec.errors.append(f"llm log: {rec_exc}")
        if runtime is not None:
            runtime.event("llm_end", provider=provider, model=model,
                          purpose=purpose, duration_ms=int((time.perf_counter() - t0) * 1000),
                          status="ok", retry_count=0)
        return out


def coverage_state(gap_meta: dict[str, Any]) -> tuple[str, str]:
    """Ánh xạ meta của QueryDecomposer.fill -> (trạng thái span, lý do).

    Nguyên tắc fidelity (audit P-A): span không được KAI điều chưa xảy ra.
    - KHÔNG có "stop_reason" trong meta -> decomposer NO-OP (câu đơn,
      should_check=False, không LLM coverage) -> SKIPPED (chưa kiểm tra
      coverage), không phải INSUFFICIENT (bug fidelity đã phát hiện:
      S1/S5 Qwen thật trước fix gán INSUFFICIENT "unknown" cho đường
      no-op đơn ý).
    - "covered" -> OK (mọi ý đã đủ căn cứ, coverage đã CHẠY).
    - "max_rounds"/"budget_evidence" -> INSUFFICIENT (chạy thật, hết
      ngân sách, vẫn còn ý thiếu căn cứ).
    - "coverage_unparsed" -> FAILED (chạy thật nhưng parse LLM lỗi,
      dừng an toàn).
    """
    if "stop_reason" not in (gap_meta or {}):
        return SKIPPED, "câu đơn (lọc rẻ) — không kiểm tra coverage, không LLM"
    stop = str(gap_meta.get("stop_reason") or "")
    if stop == "covered":
        return OK, "mọi ý con đã đủ căn cứ (coverage đã chạy)"
    if stop in ("max_rounds", "budget_evidence"):
        return INSUFFICIENT, (
            f"hết ngân sách ({stop}), vẫn còn ý con thiếu căn cứ"
        )
    if stop == "coverage_unparsed":
        return FAILED, "dừng an toàn: không parse được JSON coverage của LLM"
    return INSUFFICIENT, f"chưa đủ căn cứ (stop_reason={stop or 'unknown'})"


__all__ = [
    "FAILED",
    "INSUFFICIENT",
    "LLMCall",
    "OK",
    "SKIPPED",
    "EMPTY",
    "Span",
    "TracedLLM",
    "TraceRecorder",
    "coverage_state",
    "RuntimeTrace",
    "RuntimeStage",
    "current_runtime_trace",
    "set_runtime_trace",
    "reset_runtime_trace",
]
