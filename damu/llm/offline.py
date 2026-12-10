"""Deterministic offline providers.

They implement the same roles as Claude/Gemini so the full pipeline runs (and is regression-tested)
without network access or API keys. They are deliberately conservative and much less capable than the
real models:
  * RuleBasedReasoner  - regex report abstraction, score-based adjudication, metric-based QA
  * ClassicalLocalizer - local-contrast blob detector that sees ONLY the rendered PNG + text context
                         (exactly what Gemini sees), never the DICOM data or ground truth
"""
from __future__ import annotations

import re

import cv2
import numpy as np

from damu.imaging.render import decode_png
from damu.io.report import ReportDocument
from damu.llm.base import LLMError, LocalizationContext
from damu.llm.schemas import (
    Attenuation,
    Candidate,
    Finding,
    FusionDecision,
    ImageRef,
    Laterality,
    QAReview,
    ReportParse,
    SliceBox,
    SliceDetections,
)

_LESION = re.compile(r"\b(mass|masses|nodule|lesion|tumou?r|cyst|metastas[ie]s|lymph node|node|opacity|"
                     r"hemangioma|consolidation)\b", re.I)
_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:x\s*(\d+(?:\.\d+)?)\s*)?(?:x\s*(\d+(?:\.\d+)?)\s*)?(cm|mm)\b", re.I)
_BENIGN = re.compile(r"\b(benign|simple cyst|incidental|granuloma|hemangioma|stable|unchanged|"
                     r"no evidence of malignancy|likely benign)\b", re.I)
_SUSPICIOUS = re.compile(r"\b(suspicious|malignan\w*|carcinoma|cancer|metasta\w*|neoplas\w*|tumou?r|"
                         r"spiculated|hepatocellular|lymphoma|sarcoma|li-?rads\s*[45])\b", re.I)
_NEGATED = re.compile(r"\b(no|without|negative for)\b[^.]{0,40}$", re.I)
_IMGREF = re.compile(r"(?:series\s*(\d+)\s*,?\s*)?image\s*(?:number\s*)?(\d+)", re.I)
_LOBE = re.compile(r"\b(right|left)\s+(upper|middle|lower)\s+lobe(?:,?\s*([a-z ]+?)\s+segment)?", re.I)
_LIVER_SEG = re.compile(r"\bsegment\s*(\d|[ivx]+)\b", re.I)
_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8}


def _sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text)
    return [s.strip() for s in re.split(r"(?<=[a-z0-9\)])[.;]\s+(?=[A-Z])", text) if s.strip()]


def _section(text: str, name: str, stop: str) -> str | None:
    m = re.search(name + r"\s*:(.*?)(?:" + stop + r"\s*:|$)", text, re.S | re.I)
    return m.group(1) if m else None


class RuleBasedReasoner:
    name = "offline:rule-based"

    # -- report ---------------------------------------------------------------------------
    def parse_report(self, report: ReportDocument) -> ReportParse:
        text = report.redacted_text
        if not text.strip():
            raise LLMError("report has no extractable text (scanned PDF?) - offline parser cannot read it")
        findings_txt = _section(text, "FINDINGS", "IMPRESSION") or text
        impression = _section(text, "IMPRESSION", "(?:Electronically signed|ADDENDUM)") or ""
        exam = re.search(r"Exam:\s*([A-Z][A-Z ()/,\-]+?)(?:\s+Exam date|\n|$)", text)
        out: list[Finding] = []
        for sent in _sentences(findings_txt):
            # a sentence may contain several lesions ("... mass ...; incidental nodule ...")
            for clause in re.split(r"(?<=\))\.\s+|\.\s+(?=Incidental)", sent):
                lm, sm = _LESION.search(clause), _SIZE.search(clause)
                if not lm or not sm or _NEGATED.search(clause[: lm.start()]):
                    continue
                f = self._finding(clause, sm, impression, len(out) + 1)
                if f:
                    out.append(f)
        return ReportParse(exam=exam.group(1).strip() if exam else None,
                           iv_contrast=bool(re.search(r"with (iv )?contrast|C\+", text, re.I)) or None,
                           findings=out, notes="Parsed by offline rule-based parser; verify against report.")

    def _finding(self, s: str, sm: re.Match, impression: str, n: int) -> Finding | None:
        unit = sm.group(4).lower()
        dims = [float(g) * (10.0 if unit == "cm" else 1.0) for g in sm.groups()[:3] if g]
        low = s.lower()
        organ = "other"
        lat: Laterality = "unknown"
        att: Attenuation = "unknown"
        if re.search(r"hepatic|\bliver\b", low):
            organ = "liver"
        elif re.search(r"\blobe\b|\blung\b|pulmonary|lingula", low):
            organ = "lung"
        elif re.search(r"segment\s*\d", low):
            organ = "liver"
        m = re.search(r"\b(right|left)\b", low)
        sub = None
        lobe = _LOBE.search(s)
        if lobe:
            sub = lobe.group(0)
        seg = _LIVER_SEG.search(s) if organ == "liver" else None
        if seg:
            g = seg.group(1).lower()
            segn = int(g) if g.isdigit() else _ROMAN.get(g, 0)
            sub = f"segment {segn}"
            if segn in (5, 6, 7, 8):
                lat = "right"
            elif segn in (2, 3, 4):
                lat = "left"
        if m and lat == "unknown":
            lat = "right" if m.group(1) == "right" else "left"
        if re.search(r"hypoattenuat|hypodens|low attenuation|hypoenhanc", low):
            att = "hypodense"
        elif re.search(r"\bcyst", low):
            att = "cystic"
        elif re.search(r"ground[- ]glass", low):
            att = "ground_glass"
        elif re.search(r"calcif", low):
            att = "calcified"
        elif re.search(r"hyperattenuat|hyperdens", low):
            att = "hyperdense"
        elif organ == "lung" or re.search(r"soft tissue|solid", low):
            att = "soft_tissue"
        refs = [ImageRef(series_number=int(a) if a else None, image_number=int(b)) for a, b in _IMGREF.findall(s)]
        benign_m = _BENIGN.search(s)
        benign = benign_m is not None
        # suspicious wording either in the sentence or in an impression line naming the same size
        size_cm = f"{dims[0] / 10:g}"
        imp_lines = [ln for ln in re.split(r"\s(?=\d\.\s)", impression) if size_cm in ln or f"{dims[0]:g} mm" in ln]
        suspicious = bool(_SUSPICIOUS.search(s)) or any(_SUSPICIOUS.search(ln) for ln in imp_lines)
        is_target = (not benign) and (suspicious or re.search(r"\bmass\b", low) is not None)
        why = ("benign/incidental wording: " + benign_m.group(0)) if benign_m else \
              ("suspicious wording in findings/impression" if suspicious else "described as a mass")
        return Finding(finding_id=f"F{n}", description=s.strip(), is_target=bool(is_target), target_rationale=why,
                       diagnosis=None, organ=organ, laterality=lat, sublocation=sub, size_mm=dims, image_refs=refs,
                       attenuation=att, confidence=0.6)

    # -- adjudication ---------------------------------------------------------------------
    def adjudicate(self, finding: Finding, candidates: list[Candidate], context: dict) -> FusionDecision:
        ok = sorted([c for c in candidates if not c.hard_violations], key=lambda c: c.score, reverse=True)
        if not ok:
            return FusionDecision(finding_id=finding.finding_id, selected_candidate_id=None, confidence=0.9,
                                  rationale="Every candidate violates a hard constraint (side/organ/size).",
                                  concerns=["no consistent candidate"])
        best = ok[0]
        concerns: list[str] = []
        if best.score < 0.5:
            return FusionDecision(finding_id=finding.finding_id, selected_candidate_id=None, confidence=0.7,
                                  rationale=f"Best candidate {best.candidate_id} scores only {best.score:.2f}.",
                                  concerns=["weak evidence"])
        if len(ok) > 1 and ok[1].score > best.score - 0.05:
            d = np.linalg.norm(np.subtract(ok[1].center_mm, best.center_mm))
            # closer than ~the reported lesion size = two pieces of the same lesion, not two rivals
            same_lesion = d <= max(15.0, 0.6 * max(finding.size_mm)) if finding.size_mm else d <= 15
            if not same_lesion:
                return FusionDecision(finding_id=finding.finding_id, selected_candidate_id=None, confidence=0.6,
                                      rationale=f"{best.candidate_id} and {ok[1].candidate_id} are equally plausible.",
                                      concerns=["ambiguous candidates"])
        return FusionDecision(finding_id=finding.finding_id, selected_candidate_id=best.candidate_id,
                              confidence=round(min(0.95, best.score), 2),
                              rationale=f"Highest-scoring consistent candidate ({best.score:.2f}): "
                                        f"{best.laterality}, {best.extent_mm[0]:.0f}x{best.extent_mm[1]:.0f}x"
                                        f"{best.extent_mm[2]:.0f} mm, {best.n_supporting_slices} slices.",
                              concerns=concerns)

    # -- QA -------------------------------------------------------------------------------
    def final_review(self, finding: Finding, metrics: dict, overlay_png: bytes | None) -> QAReview:
        issues = []
        r = metrics.get("size_ratio_vs_report")
        if r is not None and not (0.67 <= r <= 1.5):
            issues.append(f"contour size differs from report (ratio {r:.2f})")
        if metrics.get("registration_ncc", 1.0) < 0.6:
            issues.append(f"low registration similarity (NCC {metrics['registration_ncc']:.2f})")
        if metrics.get("laterality_measured") not in (None, finding.laterality, "unknown") and \
                finding.laterality in ("right", "left"):
            issues.append("contour laterality differs from report")
        if metrics.get("volume_cc", 0) <= 0:
            issues.append("empty contour")
        return QAReview(acceptable=not issues, issues=issues, confidence=0.6, reviewer=self.name)


class ClassicalLocalizer:
    """Image-only lesion detector used as an offline stand-in for Gemini."""

    name = "offline:classical-cad"

    def __init__(self, contrast_threshold: float = 38.0):
        self.T = contrast_threshold

    def localize(self, png: bytes, ctx: LocalizationContext) -> SliceDetections:
        img = decode_png(png)
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        H, W = img.shape
        f = ctx.pixel_mm  # mm per display pixel -> work at 1 mm/pixel
        w1, h1 = max(8, round(W * f)), max(8, round(H * f))
        small = cv2.resize(img, (w1, h1), interpolation=cv2.INTER_AREA)
        sm = cv2.GaussianBlur(small.astype(np.float32), (0, 0), 1.0)
        bg = cv2.medianBlur(small, 61).astype(np.float32)
        diff = sm - bg
        hull_info = self._lung_hull(small) if ctx.window_name.startswith("lung") else None
        body_mid = self._body_midline(small)
        want = -1 if ctx.finding.attenuation in ("hypodense", "cystic", "fat", "ground_glass") else 1
        rep = max(ctx.finding.size_mm) if ctx.finding.size_mm else None
        boxes: list[SliceBox] = []
        passes = [(1, False), (-1, False)] + ([(1, True)] if hull_info is not None else [])
        for polarity, hull_pass in passes:
            raw = (polarity * diff > self.T).astype(np.uint8)
            if hull_pass and hull_info is not None:
                # second look: tissue inside each lung's outline (incl. bites at its edge), which separates a
                # tumour touching the chest wall from the chest wall itself
                lung_inside, lung_px = hull_info
                raw = ((sm > 150) & lung_inside & ~lung_px).astype(np.uint8)
            cand = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, lab, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
            for i in range(1, n):
                x, y, bw, bh, area = st[i]
                eqd = 2 * np.sqrt(area / np.pi)
                # with a reported size, ignore blobs far smaller than the described lesion (vessels, airway
                # walls), as a radiologist looking for a 5 cm mass would; a slice through the tip of the
                # lesion is still at least ~30% of its size
                min_d = max(3.0, 0.3 * rep) if rep else 3.0
                if eqd < min_d or eqd > 90 or x == 0 or y == 0 or x + bw >= w1 or y + bh >= h1:
                    continue
                compact = area / (np.pi / 4 * max(bw, bh) ** 2)
                if compact < (0.3 if hull_pass else 0.45):  # tumours at the chest wall can be spiculated
                    continue
                if hull_pass and body_mid is not None and abs(x + bw / 2 - body_mid[0]) < 0.35 * body_mid[1]:
                    continue  # the second look is for the outer chest wall; centrally sit the heart and hilum
                comp = (lab == i).astype(np.uint8)
                ring = cv2.dilate(comp, np.ones((9, 9), np.uint8)) - cv2.dilate(comp, np.ones((3, 3), np.uint8))
                inside = float(sm[comp > 0].mean())
                around = float(np.median(sm[ring > 0]))
                if polarity < 0 and np.median(small[comp > 0]) < 12:  # air (lung base, bowel gas), not a lesion
                    continue
                if (small[ring > 0] < 3).mean() > 0.3:  # abuts air outside the patient
                    continue
                contrast = abs(inside - around)
                if contrast < self.T * 0.8:
                    continue
                conf = float(np.clip(0.25 + 0.45 * min(contrast / 120, 1) + 0.3 * compact, 0, 0.98))
                # patient right = image left
                side = "right" if (x + bw / 2) < w1 / 2 - 4 else ("left" if (x + bw / 2) > w1 / 2 + 4 else "midline")
                match = polarity == want
                if ctx.finding.laterality in ("right", "left"):
                    match &= side == ctx.finding.laterality
                if rep:
                    match &= 0.25 * rep <= max(bw, bh) <= 2.0 * rep
                kind = "hyperdense" if polarity > 0 else "hypodense"
                boxes.append(SliceBox(
                    box_2d=[int(y / h1 * 1000), int(x / w1 * 1000), int((y + bh) / h1 * 1000),
                            int((x + bw) / w1 * 1000)],
                    label=f"{kind} focal lesion, image-{'left' if side == 'right' else 'right' if side == 'left' else 'centre'}",
                    matches_description=bool(match), confidence=round(conf, 3)))
        return SliceDetections(boxes=boxes)

    @staticmethod
    def _body_midline(small: np.ndarray) -> tuple[float, float] | None:
        """(midline column, half body width) of the patient on a 1 mm image; None if no body is found."""
        body = (small > 25).astype(np.uint8)  # anything denser than air outside the patient
        n, lab, st, cent = cv2.connectedComponentsWithStats(body, connectivity=8)
        if n < 2:
            return None
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        return float(cent[i][0]), float(st[i, cv2.CC_STAT_WIDTH]) / 2

    @staticmethod
    def _lung_hull(small: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(each lung's convex hull, lung pixels) on a lung-window image (1 mm pixels). Stateless: slices are
        processed concurrently by several threads."""
        lung = (small < 150).astype(np.uint8)  # below about -460 HU in the lung window
        n, lab, st, _ = cv2.connectedComponentsWithStats(lung, connectivity=8)
        h, w = small.shape
        hull = np.zeros_like(lung)
        keep = np.zeros_like(lung)
        for i in range(1, n):
            x, y, bw, bh, area = st[i]
            if area < 400 or x == 0 or y == 0 or x + bw >= w or y + bh >= h:  # tiny, or air outside the body
                continue
            comp = (lab == i).astype(np.uint8)
            keep |= comp
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.fillPoly(hull, [cv2.convexHull(max(cnts, key=cv2.contourArea))], 1)
        return hull.astype(bool), keep.astype(bool)

    def review_overlay(self, png: bytes, finding: Finding, metrics: dict) -> QAReview:
        return QAReview(acceptable=None, issues=["visual review not performed (offline mode)"], confidence=0.0,
                        reviewer=self.name)
