"""Coarse deterministic anatomy used to ground LLM statements (body, lungs, midline)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from damu.io.dicom_io import CTSeries


@dataclass
class Anatomy:
    body: np.ndarray  # bool (k,r,c)
    lungs: np.ndarray  # bool (k,r,c)
    midline_col: np.ndarray  # per-slice body centroid column (float, nan where no body)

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

    cols = np.arange(a.shape[2])
    counts = body.sum(axis=(1, 2)).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        midline = (body.sum(axis=1) * cols).sum(axis=1) / counts
    return Anatomy(body=body, lungs=lungs, midline_col=midline)
