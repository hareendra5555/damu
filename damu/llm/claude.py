"""Claude adapter (Anthropic Messages API).

Structured output uses a forced tool call whose input_schema is the pydantic schema, then the tool input
is validated with pydantic. Validation failures are retried.
"""
from __future__ import annotations

import base64
import json
import time

from damu.io.report import ReportDocument
from damu.llm import prompts
from damu.llm.base import NULL_AUDIT, AuditLog, CallBudget, LLMError, inline_json_schema, sha256, with_retries
from damu.llm.schemas import Candidate, Finding, FusionDecision, QAReview, ReportParse

DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"


class ClaudeReasoner:
    def __init__(self, client=None, model: str = DEFAULT_CLAUDE_MODEL, *, audit: AuditLog = NULL_AUDIT,
                 send_pdf: bool = False, max_tokens: int = 4096, timeout_s: float = 120.0, max_attempts: int = 3,
                 budget: CallBudget | None = None):
        if client is None:
            import anthropic  # deferred so offline use needs no SDK/key

            # SDK retries off: retries are classified, budgeted and audited in with_retries
            client = anthropic.Anthropic(timeout=timeout_s, max_retries=0)
        self.max_attempts = max_attempts
        self.budget = budget
        self.client = client
        self.model = model
        self.audit = audit
        self.send_pdf = send_pdf
        self.max_tokens = max_tokens
        self.name = f"claude:{model}"

    # -- core -------------------------------------------------------------------------------
    def _structured(self, *, system: str, content: list, schema_cls, tool_name: str, task: str):
        tool = {"name": tool_name, "description": f"Return the {task} result.",
                "input_schema": inline_json_schema(schema_cls)}

        def call():
            t0 = time.time()
            resp = self.client.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=system,
                messages=[{"role": "user", "content": content}],
                tools=[tool], tool_choice={"type": "tool", "name": tool_name})
            block = next((b for b in resp.content if getattr(b, "type", None) == "tool_use"
                          and getattr(b, "name", None) == tool_name), None)
            if block is None:
                raise LLMError(f"Claude returned no {tool_name} tool call")
            result = schema_cls.model_validate(block.input)
            self.audit.record(provider="claude", model=self.model, task=task, latency_s=round(time.time() - t0, 2),
                              request_text=[c.get("text") for c in content if c.get("type") == "text"],
                              request_images=[sha256(base64.b64decode(c["source"]["data"]))
                                              for c in content if c.get("type") in ("image", "document")],
                              response=block.input)
            return result

        return with_retries(call, what=f"Claude {task}", attempts=self.max_attempts, budget=self.budget)

    # -- roles ------------------------------------------------------------------------------
    def parse_report(self, report: ReportDocument) -> ReportParse:
        content: list = []
        if self.send_pdf and report.pdf_bytes:
            content.append({"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                                           "data": base64.b64encode(report.pdf_bytes).decode()}})
        elif not report.redacted_text.strip():
            raise LLMError("report has no extractable text; enable send_pdf (PHI leaves the institution) or OCR it")
        content.append({"type": "text", "text": prompts.REPORT_USER.format(report=report.redacted_text)})
        return self._structured(system=prompts.REPORT_SYSTEM, content=content, schema_cls=ReportParse,
                                tool_name="record_report_findings", task="report_parse")

    def adjudicate(self, finding: Finding, candidates: list[Candidate], context: dict) -> FusionDecision:
        text = prompts.ADJUDICATE_USER.format(
            finding=finding.model_dump_json(indent=1),
            context=json.dumps(context, indent=1),
            candidates=json.dumps([c.model_dump() for c in candidates], indent=1))
        decision = self._structured(system=prompts.ADJUDICATE_SYSTEM, content=[{"type": "text", "text": text}],
                                    schema_cls=FusionDecision, tool_name="select_candidate", task="adjudicate")
        decision.finding_id = finding.finding_id
        return decision

    def final_review(self, finding: Finding, metrics: dict, overlay_png: bytes | None) -> QAReview:
        content: list = []
        note = "No image attached."
        if overlay_png:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                        "data": base64.b64encode(overlay_png).decode()}})
            note = ("The attached montage shows the draft contour (red) on the planning CT, radiological "
                    "convention (patient right on image left).")
        content.append({"type": "text", "text": prompts.REVIEW_USER.format(
            finding=finding.model_dump_json(indent=1), metrics=json.dumps(metrics, indent=1), image_note=note)})
        review = self._structured(system=prompts.REVIEW_SYSTEM, content=content, schema_cls=QAReview,
                                  tool_name="record_review", task="final_review")
        review.reviewer = self.name
        return review
