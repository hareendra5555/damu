"""Find lung lesions with the free local 3D network (an on-device alternative to a cloud image model).

The report says which lung and, usually, which image. The network sweeps that part of the chest; every blob it
marks becomes a candidate that goes through exactly the same measurement, scoring and hard-constraint checks as
the image model's candidates (damu.fusion.candidates). The reasoner then chooses among all of them.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

from damu.fusion.candidates import Box3D, build_candidates
from damu.imaging import nodule_net
from damu.imaging.anatomy import Anatomy
from damu.io.dicom_io import CTSeries
from damu.llm.schemas import Candidate, Finding

log = logging.getLogger("damu.learned_finder")
LABEL = "3D lesion network"


def sweep_bounds(ct: CTSeries, anat: Anatomy, f: Finding, ref_k: list[int], *, z_half_mm: float = 80.0,
                 pad_mm: float = 15.0) -> tuple[np.ndarray, np.ndarray] | None:
    """Box (k, r, c) to sweep: the lung on the reported side (padded, to keep tumours on the chest wall), and
    the slices around the image the report cites (all lung slices if it cites none)."""
    lungs = anat.lungs
    if not lungs.any():
        return None
    sx, sy, sz = ct.spacing
    ncol = lungs.shape[2]
    x0, x1 = ct.physical(0, 0, 0)[0], ct.physical(0, 0, 1)[0]
    x_of_col = x0 + (x1 - x0) * np.arange(ncol)
    side = np.ones(ncol, bool)
    mid = float(np.nanmedian(anat.midline_x_mm)) if np.isfinite(anat.midline_x_mm).any() else None
    if mid is not None and f.laterality in ("left", "right"):
        side = x_of_col > mid if f.laterality == "left" else x_of_col < mid  # LPS: +x is the patient's left
    sel = lungs[:, :, side]
    if not sel.any():
        sel, side = lungs, np.ones(ncol, bool)
    ks = np.nonzero(sel.any(axis=(1, 2)))[0]
    k_lo, k_hi = int(ks.min()), int(ks.max()) + 1
    if ref_k:
        half = max(z_half_mm, 1.2 * max(f.size_mm)) if f.size_mm else z_half_mm
        kc = float(np.mean(ref_k))
        k_lo, k_hi = max(k_lo, int(np.floor(kc - half / sz))), min(k_hi, int(np.ceil(kc + half / sz)) + 1)
        if k_hi - k_lo < 8:  # cited image lies outside the lungs: fall back to all lung slices
            k_lo, k_hi = int(ks.min()), int(ks.max()) + 1
    rows = np.nonzero(sel[k_lo:k_hi].any(axis=(0, 2)))[0]
    cols = np.nonzero(side)[0][np.nonzero(sel[k_lo:k_hi].any(axis=(0, 1)))[0]]
    if len(rows) == 0 or len(cols) == 0:
        return None
    pr, pc = int(np.ceil(pad_mm / sy)), int(np.ceil(pad_mm / sx))
    lo = np.array([k_lo, max(0, rows.min() - pr), max(0, cols.min() - pc)])
    hi = np.array([k_hi, min(lungs.shape[1], rows.max() + 1 + pr), min(lungs.shape[2], cols.max() + 1 + pc)])
    return lo, hi


def blobs_to_clusters(ct: CTSeries, prob: np.ndarray, lo, *, threshold: float = 0.5, min_diameter_mm: float = 3.0
                      ) -> list[list[Box3D]]:
    """Each connected blob of lesion probability becomes one cluster of per-slice boxes."""
    sx, sy, sz = ct.spacing
    vox_mm3 = sx * sy * sz
    lab, n = ndimage.label(prob >= threshold)
    clusters: list[list[Box3D]] = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        comp = lab[sl] == i
        if (6 * comp.sum() * vox_mm3 / np.pi) ** (1 / 3) < min_diameter_mm:
            continue
        conf = float(np.clip(prob[sl][comp].mean(), 0, 1))
        boxes = []
        for dk in range(comp.shape[0]):
            rr, cc = np.nonzero(comp[dk])
            if len(rr) == 0:
                continue
            k = int(lo[0] + sl[0].start + dk)
            r0, r1 = lo[1] + sl[1].start + rr.min() - 0.5, lo[1] + sl[1].start + rr.max() + 0.5
            c0, c1 = lo[2] + sl[2].start + cc.min() - 0.5, lo[2] + sl[2].start + cc.max() + 0.5
            boxes.append(Box3D(k, ct.physical(k, (r0 + r1) / 2, (c0 + c1) / 2), float((c1 - c0) * sx),
                               float((r1 - r0) * sy), (float(r0), float(c0), float(r1), float(c1)), conf, LABEL, True))
        if boxes:
            clusters.append(boxes)
    return clusters


def find_candidates(ct: CTSeries, anat: Anatomy, f: Finding, ref_k: list[int]) -> tuple[list[Candidate], dict]:
    """Candidates from the local network (ids N1, N2, ...) and a small info dict for the QA report."""
    info: dict = {"used": False}
    box = sweep_bounds(ct, anat, f, ref_k)
    if box is None:
        info["reason"] = "no lung found to sweep"
        return [], info
    lo, hi = box
    cp = nodule_net.predict_box(ct, lo, hi, overlap=0.1)
    min_d = max(3.0, 0.3 * max(f.size_mm)) if f.size_mm else 3.0
    clusters = blobs_to_clusters(ct, cp.prob, lo, min_diameter_mm=min_d)
    cands = build_candidates(ct, anat, clusters, f, ref_k)
    for i, c in enumerate(cands, start=1):
        c.candidate_id = f"N{i}"
    info.update({"used": True, "swept_box_kji": [lo.tolist(), hi.tolist()], "n_candidates": len(cands)})
    return cands, info


def merge_candidates(image_model: list[Candidate], network: list[Candidate]) -> list[Candidate]:
    """One list, best score first. An image-model candidate whose centre lies inside a network candidate is the
    same lesion seen twice: the network's version (true 3D extent) is kept and labelled as confirmed."""
    kept = []
    for c in image_model:
        twin = next((n for n in network if all(
            abs(a - b) <= e / 2 + 2.0 for a, b, e in zip(c.center_mm, n.center_mm, n.extent_mm, strict=True))), None)
        if twin is None:
            kept.append(c)
        elif "also found by the image model" not in twin.labels:
            twin.labels = [*twin.labels, "also found by the image model"]
    return sorted([*network, *kept], key=lambda c: -c.score)
