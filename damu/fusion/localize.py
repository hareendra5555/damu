"""Coarse-to-fine lesion search on the diagnostic CT with the image model."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from damu.fusion.candidates import Box3D, box_to_slice, build_candidates, cluster_boxes
from damu.imaging.anatomy import Anatomy
from damu.imaging.render import draw_boxes, render_slice, window_for
from damu.io.dicom_io import CTSeries
from damu.llm.base import ImageLocalizer, LLMFatalError, LocalizationContext
from damu.llm.schemas import Candidate, Finding

log = logging.getLogger(__name__)


@dataclass
class SearchConfig:
    coarse_slices: int = 16
    reference_slices: int = 7
    fine_slices_per_candidate: int = 12
    fine_candidates: int = 3
    render_px: int = 768
    workers: int = 4
    debug_dir: Path | None = None


@dataclass
class SearchResult:
    candidates: list[Candidate]
    boxes: list[Box3D]
    sampled: list[int]
    referenced_k: list[int]
    calls: int
    window: str
    errors: list[str] = field(default_factory=list)
    attempted: int = 0

    @property
    def failure_rate(self) -> float:
        return len(self.errors) / self.attempted if self.attempted else 0.0


def _z_range(ct: CTSeries, anat: Anatomy, finding: Finding) -> tuple[int, int]:
    nk = ct.array.shape[0]
    ext = anat.lung_z_extent()
    sz = ct.spacing[2]
    if finding.organ == "lung" and ext:
        return ext
    if finding.organ in ("liver", "spleen", "kidney", "adrenal", "pancreas") and ext:
        superior_is_up = ct.image.GetDirection()[8] > 0
        base = ext[0] if superior_is_up else ext[1]
        lo, hi = (base - int(220 / sz), base + int(80 / sz)) if superior_is_up else (base - int(80 / sz), base + int(220 / sz))
        return max(0, lo), min(nk - 1, hi)
    return 0, nk - 1


def search(ct: CTSeries, anat: Anatomy, finding: Finding, localizer: ImageLocalizer,
           cfg: SearchConfig) -> SearchResult:
    window = window_for(finding.organ, finding.attenuation)
    nk = ct.array.shape[0]
    sz = ct.spacing[2]
    rep = max(finding.size_mm) if finding.size_mm else 20.0

    ref_k = [k for k in (ct.index_of_instance(r.image_number) for r in finding.image_refs) if k is not None]
    lo, hi = _z_range(ct, anat, finding)
    coarse = set(np.linspace(lo, hi, min(cfg.coarse_slices, hi - lo + 1)).round().astype(int).tolist())
    half = int(np.ceil((rep / 2 + 10) / sz))
    for k in ref_k:
        coarse |= set(np.linspace(max(0, k - half), min(nk - 1, k + half), cfg.reference_slices).round().astype(int).tolist())

    sampled: dict[int, list[Box3D]] = {}
    errors: list[str] = []
    attempted = [0]

    def run(ks):
        def one(k):
            png, disp = render_slice(ct, k, window, cfg.render_px)
            h, w = disp.shape
            ctx = LocalizationContext(finding=finding, window_name=window.name,
                                      pixel_mm=ct.spacing[0] * ct.array.shape[2] / w, image_w=w, image_h=h,
                                      slice_label=f"axial slice {k + 1} of {nk}")
            det = localizer.localize(png, ctx)
            if cfg.debug_dir and det.boxes:
                cfg.debug_dir.mkdir(parents=True, exist_ok=True)
                img = draw_boxes(png, [(b.box_2d, f"{b.confidence:.2f}{' *' if b.matches_description else ''}",
                                        (0, 255, 0) if b.matches_description else (0, 165, 255)) for b in det.boxes])
                (cfg.debug_dir / f"{finding.finding_id}_slice{k:03d}.png").write_bytes(img)
            return k, [box_to_slice(ct, k, b.box_2d, b.confidence, b.label, b.matches_description) for b in det.boxes]

        with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
            futs = [ex.submit(one, k) for k in sorted(ks) if k not in sampled]
            attempted[0] += len(futs)
            for f in futs:
                try:
                    k, bx = f.result()
                    sampled[k] = bx
                except LLMFatalError:
                    for other in futs:  # auth/budget/bad request: stop the fan-out now
                        other.cancel()
                    raise
                except Exception as e:  # a transient failure on one slice must not kill the case
                    errors.append(f"{type(e).__name__}: {e}")
                    log.warning("localisation call failed: %s", e)

    run(coarse)
    coarse_step = (hi - lo) / max(1, len(np.linspace(lo, hi, min(cfg.coarse_slices, hi - lo + 1))) - 1) * sz
    link = max(1.6 * coarse_step, 2.5 * sz, 12.0)

    def candidates_now(link_dz):
        boxes = [b for bx in sampled.values() for b in bx]
        clusters = cluster_boxes(boxes, link_dz, sampled=list(sampled))
        return build_candidates(ct, anat, clusters, finding, ref_k), boxes

    cands, _ = candidates_now(link)
    # Fine pass: every native slice through the most plausible candidates (exact z-extent, more votes)
    fine: set[int] = set()
    for c in [c for c in cands if not c.hard_violations][: cfg.fine_candidates]:
        k_lo = max(0, min(c.slice_indices) - int(np.ceil(link / sz)))
        k_hi = min(nk - 1, max(c.slice_indices) + int(np.ceil(link / sz)))
        ks = list(range(k_lo, k_hi + 1))
        if len(ks) > cfg.fine_slices_per_candidate:
            ks = np.linspace(k_lo, k_hi, cfg.fine_slices_per_candidate).round().astype(int).tolist()
        fine |= set(ks)
    run(fine)
    cands, boxes = candidates_now(link)
    return SearchResult(candidates=cands, boxes=boxes, sampled=sorted(sampled), referenced_k=ref_k,
                        calls=len(sampled), window=window.name, errors=errors, attempted=attempted[0])
