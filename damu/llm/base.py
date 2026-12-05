"""Provider roles, audit trail and shared helpers."""
from __future__ import annotations

import copy
import hashlib
import json
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from damu.io.report import ReportDocument
from damu.llm.schemas import Candidate, Finding, FusionDecision, QAReview, ReportParse, SliceDetections


class LLMError(RuntimeError):
    """A model call failed (after retries for transient errors)."""


class LLMFatalError(LLMError):
    """Non-retryable failure: authentication, permission, invalid request, budget exhausted."""


class BudgetExceeded(LLMFatalError):
    pass


class CallBudget:
    """Thread-safe cap on billable model calls for one job (every attempt counts)."""

    def __init__(self, max_calls: int | None = None):
        self.max_calls = max_calls
        self.used = 0
        self._lock = threading.Lock()

    def take(self, what: str = "model call") -> None:
        with self._lock:
            if self.max_calls is not None and self.used >= self.max_calls:
                raise BudgetExceeded(f"model-call budget of {self.max_calls} exhausted before {what}")
            self.used += 1


@dataclass
class LocalizationContext:
    finding: Finding
    window_name: str
    pixel_mm: float  # display pixel size in mm of the PNG sent
    image_w: int
    image_h: int
    slice_label: str


class ReportReasoner(Protocol):
    """Claude's role: language + clinical reasoning + adjudication."""

    name: str

    def parse_report(self, report: ReportDocument) -> ReportParse: ...

    def adjudicate(self, finding: Finding, candidates: list[Candidate], context: dict) -> FusionDecision: ...

    def final_review(self, finding: Finding, metrics: dict, overlay_png: bytes | None) -> QAReview: ...


class ImageLocalizer(Protocol):
    """Gemini's role: visual detection on rendered CT slices + visual QA of overlays."""

    name: str

    def localize(self, png: bytes, ctx: LocalizationContext) -> SliceDetections: ...

    def review_overlay(self, png: bytes, finding: Finding, metrics: dict) -> QAReview: ...


class AuditLog:
    """Append-only JSONL record of every model call (prompt, response, model, latency, image hash)."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, **entry: Any) -> None:
        if not self.path:
            return
        entry.setdefault("ts", time.time())
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")


NULL_AUDIT = AuditLog(None)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def inline_json_schema(model_cls) -> dict:
    """Pydantic JSON schema with $refs inlined and titles removed (portable across LLM APIs)."""
    schema = model_cls.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                return resolve(copy.deepcopy(defs[name]))
            return {k: resolve(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)


_TRANSIENT_NAMES = ("timeout", "connection", "overloaded", "unavailable", "ratelimit", "deadline", "temporar")


def _status(e: BaseException) -> int | None:
    for attr in ("status_code", "code", "status"):
        v = getattr(e, attr, None)
        if isinstance(v, int):
            return v
    resp = getattr(e, "response", None)
    v = getattr(resp, "status_code", None)
    return v if isinstance(v, int) else None


def is_retryable(e: BaseException) -> bool:
    """Transient (retry) vs permanent (fail fast) classification for both SDKs."""
    if isinstance(e, LLMFatalError):
        return False
    if isinstance(e, (LLMError, ValueError)):  # malformed / schema-invalid output -> ask again
        return True
    status = _status(e)
    if status is not None:
        return status in (408, 409, 429) or status >= 500
    name = type(e).__name__.lower()
    return any(t in name for t in _TRANSIENT_NAMES) or isinstance(e, (TimeoutError, ConnectionError))


def _retry_after(e: BaseException) -> float | None:
    headers = getattr(getattr(e, "response", None), "headers", None) or {}
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):  # HTTP-date form or garbage -> use our own backoff
        return None


def with_retries(fn, *, attempts: int = 3, base_delay: float = 1.5, what: str = "model call",
                 budget: CallBudget | None = None, max_delay: float = 30.0):
    last: Exception | None = None
    for i in range(attempts):
        if budget is not None:
            budget.take(what)
        try:
            return fn()
        except Exception as e:
            if not is_retryable(e):
                raise LLMFatalError(f"{what} failed permanently: {type(e).__name__}: {e}") from e
            last = e
            if i < attempts - 1:
                delay = _retry_after(e) or base_delay * (2 ** i)
                time.sleep(min(max_delay, delay) * (0.75 + 0.5 * random.random()))
    raise LLMError(f"{what} failed after {attempts} attempts: {type(last).__name__}: {last}") from last
