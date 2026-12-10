"""Fake Anthropic / google-genai clients.

They check that requests are well-formed for the real APIs and answer by delegating to the offline
providers, so the *live* adapter code paths (request building, structured-output parsing, retries,
coordinate conventions) are exercised end to end without network access.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

from damu.io.report import ReportDocument
from damu.llm.base import LocalizationContext
from damu.llm.offline import ClassicalLocalizer, RuleBasedReasoner
from damu.llm.schemas import Candidate, Finding


def _no_refs(schema) -> bool:
    s = json.dumps(schema)
    return "$ref" not in s and "$defs" not in s


_FORBIDDEN = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength",
              "maxLength", "maxItems", "oneOf", "not")


def _strict_ok(node) -> bool:
    """Mirror the structured-outputs grammar limits that would otherwise be a 400 from the real API."""
    if isinstance(node, list):
        return all(_strict_ok(v) for v in node)
    if not isinstance(node, dict):
        return True
    if any(k in node for k in _FORBIDDEN) or node.get("minItems", 0) > 1:
        return False
    if node.get("type") == "object" and node.get("additionalProperties") is not False:
        return False
    if "anyOf" in node and ("type" in node or "properties" in node):
        return False
    return all(_strict_ok(v) for v in node.values())


class FakeAnthropic:
    def __init__(self, fail_first: int = 0):
        self.calls: list[dict] = []
        self.offline = RuleBasedReasoner()
        self.fail_first = fail_first
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        assert kw["model"] and kw["max_tokens"] > 0
        # current models reject forced tool use (400), so structured output must come via output_config
        assert "tool_choice" not in kw and "tools" not in kw
        fmt = kw["output_config"]["format"]
        schema = fmt["schema"]
        assert fmt["type"] == "json_schema" and _no_refs(schema) and _strict_ok(schema)
        content = kw["messages"][0]["content"]
        text = "\n".join(c["text"] for c in content if c["type"] == "text")
        for c in content:
            if c["type"] == "image":
                assert c["source"]["media_type"] == "image/png" and c["source"]["data"]
        if self.fail_first > 0:  # malformed answer -> must be retried
            self.fail_first -= 1
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text='{"bogus": 1}')])
        props = schema["properties"]
        if "findings" in props:
            rep = re.search(r"<report>\n(.*)\n</report>", text, re.S).group(1)
            out = self.offline.parse_report(ReportDocument(Path("x"), rep, rep, None)).model_dump()
        elif "selected_candidate_id" in props:
            f_txt, rest = text.split("Report finding:\n", 1)[1].split("\n\nImage geometry context:\n", 1)
            ctx_txt, cand_txt = rest.split("\n\nCandidates (deterministic score is a heuristic prior, not ground truth):\n", 1)
            f = Finding.model_validate_json(f_txt)
            cands = [Candidate.model_validate(c) for c in json.loads(cand_txt)]
            out = self.offline.adjudicate(f, cands, json.loads(ctx_txt)).model_dump()
        elif "acceptable" in props:
            f_txt, rest = text.split("Report finding:\n", 1)[1].split("\n\nPipeline measurements:\n", 1)
            metrics = json.loads(rest.rsplit("\n\n", 1)[0])
            out = self.offline.final_review(Finding.model_validate_json(f_txt), metrics, None).model_dump()
        else:
            raise AssertionError(sorted(props))
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps(out))])


class FakeGenai:
    def __init__(self, fenced: bool = False):
        self.calls: list[dict] = []
        self.offline = ClassicalLocalizer()
        self.fenced = fenced
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, *, model, contents, config):
        self.calls.append({"model": model, "config": config})
        assert config.response_mime_type == "application/json" and _no_refs(config.response_json_schema)
        part, prompt = contents
        png = part.inline_data.data
        assert part.inline_data.mime_type == "image/png" and png[:4] == b"\x89PNG"
        if "box_2d" in json.dumps(config.response_json_schema):
            m = re.search(r"organ: (\S+); patient side: (\S+); sub-site: (.*?); reported size: (.*?); appearance: (\S+)\.",
                          prompt)
            sizes = [float(x) for x in re.findall(r"[\d.]+", m.group(4))] if "mm" in m.group(4) else []
            f = Finding(finding_id="F", description="x", is_target=True, target_rationale="x", organ=m.group(1),
                        laterality=m.group(2), size_mm=sizes, attenuation=m.group(5), confidence=1)
            px = float(re.search(r"Display pixel size ([\d.]+) mm", prompt).group(1))
            w, h = (int(v) for v in re.search(r"image (\d+)x(\d+) px", prompt).groups())
            res = self.offline.localize(png, LocalizationContext(f, "x", px, w, h, "x"))
            text = res.model_dump_json()
        else:
            text = json.dumps({"acceptable": True, "issues": [], "confidence": 0.8})
        if self.fenced:
            text = f"```json\n{text}\n```"
        return SimpleNamespace(text=text)
