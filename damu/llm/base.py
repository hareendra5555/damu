"""Provider roles, audit trail and shared helpers."""
from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from damu.io.report import ReportDocument
from damu.llm.schemas import Candidate, Finding, FusionDecision, QAReview, ReportParse, SliceDetections


class LLMError(RuntimeError):
    pass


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


def with_retries(fn, *, attempts: int = 3, base_delay: float = 1.5, what: str = "model call"):
    last: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # network errors, validation errors -> retry
            last = e
            if i < attempts - 1:
                time.sleep(base_delay * (2 ** i))
    raise LLMError(f"{what} failed after {attempts} attempts: {last}") from last
