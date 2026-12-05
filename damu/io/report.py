"""Radiology report ingestion (PDF or text) with basic PHI redaction before any external API call."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ReportDocument:
    source: Path
    text: str
    redacted_text: str
    pdf_bytes: bytes | None


_PHI_LINE = re.compile(
    r"^\s*(patient\s*name|name|mrn|medical record|dob|date of birth|accession|ssn|address|phone)\b.*$",
    re.IGNORECASE | re.MULTILINE,
)
_INLINE = [
    (re.compile(r"\b(MRN|Accession|DOB)\s*[:#]?\s*[A-Z0-9/\-]+", re.I), r"\1: [REDACTED]"),
    (re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"), "[DATE]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[ID]"),
    (re.compile(r"(signed by:?)\s*.+$", re.I | re.M), r"\1 [REDACTED]"),
]


def redact_phi(text: str) -> str:
    """Conservative, rule-based de-identification of header-style PHI.

    This is a safety net, not a certified de-identification method: production deployments must
    route reports through the institution's approved de-identification service or use a
    BAA-covered API endpoint.
    """
    out = _PHI_LINE.sub("[REDACTED HEADER LINE]", text)
    for pat, rep in _INLINE:
        out = pat.sub(rep, out)
    return out


def _pdf_text(path: Path) -> str:
    try:
        import pdfplumber

        with pdfplumber.open(path) as pdf:
            text = "\n".join((p.extract_text() or "") for p in pdf.pages)
    except Exception:
        text = ""
    if not text.strip():
        from pypdf import PdfReader

        text = "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return text


def load_report(path: str | Path) -> ReportDocument:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".pdf":
        pdf_bytes = path.read_bytes()
        text = _pdf_text(path)
    else:
        pdf_bytes = None
        text = path.read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text and pdf_bytes is None:
        raise ValueError(f"report {path} is empty")
    return ReportDocument(source=path, text=text, redacted_text=redact_phi(text), pdf_bytes=pdf_bytes)
