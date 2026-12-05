"""Gemini adapter (google-genai SDK): slice-level lesion detection and visual QA."""
from __future__ import annotations

import json
import re
import time

from damu.llm import prompts
from damu.llm.base import (
    NULL_AUDIT,
    AuditLog,
    CallBudget,
    LLMError,
    LocalizationContext,
    inline_json_schema,
    sha256,
    with_retries,
)
from damu.llm.schemas import Finding, QAReview, SliceDetections

DEFAULT_GEMINI_MODEL = "gemini-4-carbon"  # Google's "multimodal precision" tier; override with --gemini-model


def _json_text(text: str) -> str:
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    return m.group(1) if m else text


class GeminiLocalizer:
    def __init__(self, client=None, model: str = DEFAULT_GEMINI_MODEL, *, audit: AuditLog = NULL_AUDIT,
                 timeout_s: float = 120.0, max_attempts: int = 3, budget: CallBudget | None = None):
        if client is None:
            from google import genai  # deferred import
            from google.genai import types

            client = genai.Client(http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        self.max_attempts = max_attempts
        self.budget = budget
        self.client = client
        self.model = model
        self.audit = audit
        self.name = f"gemini:{model}"

    def _generate(self, *, png: bytes, prompt: str, system: str, schema_cls, task: str):
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_json_schema=inline_json_schema(schema_cls),
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH,
        )

        def call():
            t0 = time.time()
            resp = self.client.models.generate_content(
                model=self.model,
                contents=[types.Part.from_bytes(data=png, mime_type="image/png"), prompt],
                config=config)
            text = getattr(resp, "text", None)
            if not text:
                raise LLMError("Gemini returned an empty response")
            result = schema_cls.model_validate_json(_json_text(text))
            self.audit.record(provider="gemini", model=self.model, task=task, latency_s=round(time.time() - t0, 2),
                              request_text=prompt, request_images=[sha256(png)], response=json.loads(_json_text(text)))
            return result

        return with_retries(call, what=f"Gemini {task}", attempts=self.max_attempts, budget=self.budget)

    def localize(self, png: bytes, ctx: LocalizationContext) -> SliceDetections:
        f = ctx.finding
        prompt = prompts.LOCALIZE_USER.format(
            slice_label=ctx.slice_label, window=ctx.window_name, pixel_mm=ctx.pixel_mm, w=ctx.image_w, h=ctx.image_h,
            w_mm=ctx.image_w * ctx.pixel_mm, h_mm=ctx.image_h * ctx.pixel_mm, description=f.description,
            organ=f.organ, laterality=f.laterality, sublocation=f.sublocation or "not stated",
            size=(" x ".join(f"{s:g}" for s in f.size_mm) + " mm") if f.size_mm else "not stated",
            attenuation=f.attenuation)
        return self._generate(png=png, prompt=prompt, system=prompts.LOCALIZE_SYSTEM, schema_cls=SliceDetections,
                              task="localize")

    def review_overlay(self, png: bytes, finding: Finding, metrics: dict) -> QAReview:
        prompt = prompts.VISUAL_REVIEW_USER.format(
            description=finding.description,
            size=(" x ".join(f"{s:g}" for s in finding.size_mm) + " mm") if finding.size_mm else "not stated")
        review = self._generate(png=png, prompt=prompt, system=prompts.REVIEW_SYSTEM, schema_cls=QAReview,
                                task="visual_review")
        review.reviewer = self.name
        return review
