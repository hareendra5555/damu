"""Coarse deterministic anatomy used to ground LLM statements (body, lungs, midline)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from damu.io.dicom_io import CTSeries
from damu.llm.schemas import Laterality


@dataclass
class Anatomy:
    body: np.ndarray  # bool (k,r,c)
    lungs: np.ndarray  # bool (k,r,c)
    midline_x_mm: np.ndarray  # per-slice patient-x (LPS, +x = patient LEFT) of the body centroid; nan if no body

    def lung_z_extent(self) -> tuple[int, int] | None:
        ks = np.nonzero(self.lungs.any(axis=(1, 2)))[0]
        return (int(ks.min()), int(ks.max())) if len(ks) else None


def _largest_component(mask: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def compute_anatomy(ct: CTSeries) -> Anatomy:
    a = ct.array
    body = _largest_component(a > -400)
    for k in range(body.shape[0]):  # fill per slice so lungs/airways are inside the body
        body[k] = ndimage.binary_fill_holes(body[k])
    body = ndimage.binary_opening(body, iterations=2) & body
    body = _largest_component(body)

    air_inside = (a < -400) & body
    lab, n = ndimage.label(air_inside)
    voxel_cc = float(np.prod(ct.spacing)) / 1000.0
    lungs = np.zeros_like(body)
    if n:
        sizes = ndimage.sum(air_inside, lab, range(1, n + 1)) * voxel_cc
        keep = [i + 1 for i, s in enumerate(sizes) if s > 50.0]  # lungs/large airways; drops bowel gas
        lungs = np.isin(lab, keep)

    # Body centroid per slice, converted to patient coordinates so laterality never depends on how the
    # pixels are stored (head/feet first, supine/prone, flipped rows or columns).
    midline = np.full(a.shape[0], np.nan)
    for k in range(a.shape[0]):
        rr, cc = np.nonzero(body[k])
        if len(rr):
            midline[k] = ct.physical(k, rr.mean(), cc.mean())[0]
    return Anatomy(body=body, lungs=lungs, midline_x_mm=midline)


def laterality_at(ct: CTSeries, anat: Anatomy, point_mm, tolerance_mm: float = 8.0) -> Laterality:
    """Patient side of a physical point relative to the body midline on its slice (DICOM LPS: +x = left)."""
    k = int(np.clip(round(ct.index(point_mm)[0]), 0, ct.array.shape[0] - 1))
    mid = anat.midline_x_mm[k]
    if not np.isfinite(mid):
        return "unknown"
    off = float(point_mm[0]) - mid
    return "left" if off > tolerance_mm else ("right" if off < -tolerance_mm else "midline")
