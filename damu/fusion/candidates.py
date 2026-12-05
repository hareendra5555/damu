"""Turn per-slice image-model boxes into 3D candidates and ground them with CT measurements."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from damu.imaging.anatomy import Anatomy
from damu.io.dicom_io import CTSeries
from damu.llm.schemas import Candidate, Finding


@dataclass
class Box3D:
    k: int
    center_mm: np.ndarray  # physical centre of the box on slice k
    w_mm: float
    h_mm: float
    rc: tuple[float, float, float, float]  # r0, c0, r1, c1 continuous slice indices
    confidence: float
    label: str
    matches: bool


def box_to_slice(ct: CTSeries, k: int, box_2d: list[int], conf: float, label: str, matches: bool) -> Box3D:
    """[ymin,xmin,ymax,xmax] (0-1000 of the rendered full slice) -> slice indices and mm."""
    rows, cols = ct.array.shape[1:]
    y0, x0, y1, x1 = box_2d
    r0, r1 = y0 / 1000 * rows - 0.5, y1 / 1000 * rows - 0.5
    c0, c1 = x0 / 1000 * cols - 0.5, x1 / 1000 * cols - 0.5
    center = ct.physical(k, (r0 + r1) / 2, (c0 + c1) / 2)
    return Box3D(k, center, (c1 - c0) * ct.spacing[0], (r1 - r0) * ct.spacing[1], (r0, c0, r1, c1),
                 conf, label, matches)


def cluster_boxes(boxes: list[Box3D], link_dz_mm: float, sampled: list[int] | None = None,
                  max_rank_gap: int = 2) -> list[list[Box3D]]:
    """Single-linkage clustering of boxes across slices (union-find).

    Boxes on two slices only link if those slices are neighbours among the *examined* slices (at most
    ``max_rank_gap`` apart, tolerating one missed detection): an examined slice with no detection between
    them means the structures are not continuous.
    """
    n = len(boxes)
    parent = list(range(n))
    rank = {k: i for i, k in enumerate(sorted(set(sampled or [b.k for b in boxes])))}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            dz = abs(a.center_mm[2] - b.center_mm[2])
            dxy = np.linalg.norm(a.center_mm[:2] - b.center_mm[:2])
            sa, sb = max(a.w_mm, a.h_mm), max(b.w_mm, b.h_mm)
            if a.k == b.k:
                linked = dxy < 0.35 * max(sa, sb)  # duplicate boxes on the same slice
            else:
                linked = (dz <= link_dz_mm and abs(rank[a.k] - rank[b.k]) <= max_rank_gap
                          and dxy <= 0.5 * max(sa, sb) + 3.0 and max(sa, sb) / max(min(sa, sb), 1) < 3.5)
            if linked:
                parent[find(i)] = find(j)
    groups: dict[int, list[Box3D]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(boxes[i])
    return list(groups.values())


def _ring_stats(ct: CTSeries, anat: Anatomy, center_idx, semi_vox):
    k0 = np.maximum(np.floor(center_idx - semi_vox * 1.8).astype(int), 0)
    k1 = np.minimum(np.ceil(center_idx + semi_vox * 1.8).astype(int) + 1, ct.array.shape)
    sub = ct.array[k0[0]:k1[0], k0[1]:k1[1], k0[2]:k1[2]]
    lung = anat.lungs[k0[0]:k1[0], k0[1]:k1[1], k0[2]:k1[2]]
    kk, rr, cc = np.ogrid[k0[0]:k1[0], k0[1]:k1[1], k0[2]:k1[2]]
    d = (((kk - center_idx[0]) / semi_vox[0]) ** 2 + ((rr - center_idx[1]) / semi_vox[1]) ** 2
         + ((cc - center_idx[2]) / semi_vox[2]) ** 2)
    core = d <= 0.35 ** 2
    shell = (d > 1.15 ** 2) & (d <= 1.8 ** 2)
    if not core.any():
        core = d <= d.min() + 1e-6
    return (float(np.median(sub[core])), float(np.median(sub[shell])) if shell.any() else float("nan"),
            float(lung[shell].mean()) if shell.any() else 0.0)


def build_candidates(ct: CTSeries, anat: Anatomy, clusters: list[list[Box3D]], finding: Finding,
                     ref_k: list[int]) -> list[Candidate]:
    sx, sy, sz = ct.spacing
    lung_ks = np.nonzero(anat.lungs.any(axis=(1, 2)))[0]
    out = []
    for i, cl in enumerate(sorted(clusters, key=lambda c: -sum(b.confidence for b in c))):
        ks = sorted({b.k for b in cl})
        w = np.array([b.confidence * max(b.w_mm * b.h_mm, 1.0) for b in cl])
        xy = (np.array([b.center_mm for b in cl]) * w[:, None]).sum(0) / w.sum()
        zs = np.array([ct.physical(k, 0, 0)[2] for k in ks])
        gaps = np.diff(zs) if len(zs) > 1 else np.array([sz])
        gap = float(np.median(np.abs(gaps))) if len(gaps) else sz
        z_extent = float(abs(zs.max() - zs.min()) + gap)
        center = np.array([xy[0], xy[1], (zs.max() + zs.min()) / 2])
        ext = np.array([max(b.w_mm for b in cl), max(b.h_mm for b in cl), z_extent])

        cidx = ct.index(center)
        semi_vox = np.maximum((ext[::-1] / 2) / np.array([sz, sy, sx]), 1.0)
        core_hu, shell_hu, lung_frac = _ring_stats(ct, anat, cidx, semi_vox)

        kc = int(np.clip(round(cidx[0]), 0, ct.array.shape[0] - 1))
        mid = anat.midline_col[kc]
        off_mm = (cidx[2] - mid) * sx if np.isfinite(mid) else 0.0
        # LPS: +x is patient LEFT. Columns increase toward patient left for standard axial IOP.
        sign = np.sign(ct.iop[0]) if abs(ct.iop[0]) > 0.5 else 1.0
        off_mm *= sign
        lat = "left" if off_mm > 8 else ("right" if off_mm < -8 else "midline")

        # infradiaphragmatic: no lung within +/-15 mm in-plane at this slice and lungs exist above
        r0 = int(max(0, cidx[1] - 15 / sy)); r1 = int(min(ct.array.shape[1], cidx[1] + 15 / sy + 1))
        c0 = int(max(0, cidx[2] - 15 / sx)); c1 = int(min(ct.array.shape[2], cidx[2] + 15 / sx + 1))
        column = anat.lungs[:, r0:r1, c0:c1].any(axis=(1, 2))
        lung_here = column[kc]
        normal_z = ct.image.GetDirection()[8]  # +1 when index k increases superiorly
        above = column[kc + 1:].any() if normal_z > 0 else column[:kc].any()
        infra = bool((not lung_here) and above) or (len(lung_ks) > 0 and not lung_here and
                                                     ((normal_z > 0 and kc < lung_ks.min()) or
                                                      (normal_z < 0 and kc > lung_ks.max())))

        ref_d = None
        if ref_k:
            zref = [ct.physical(k, 0, 0)[2] for k in ref_k]
            zlo, zhi = center[2] - ext[2] / 2, center[2] + ext[2] / 2
            ref_d = float(min(0.0 if zlo <= z <= zhi else min(abs(z - zlo), abs(z - zhi)) for z in zref))

        out.append(Candidate(
            candidate_id=f"C{i + 1}", center_mm=[round(float(v), 2) for v in center],
            extent_mm=[round(float(v), 1) for v in ext], slice_indices=ks, n_supporting_slices=len(ks),
            mean_confidence=round(float(np.mean([b.confidence for b in cl])), 3),
            labels=sorted({b.label for b in cl})[:5],
            matches_description_votes=round(float(np.mean([b.matches for b in cl])), 2),
            laterality=lat, inside_lung_fraction=round(lung_frac, 3), infradiaphragmatic=infra,
            core_hu=round(core_hu, 1), shell_hu=round(shell_hu, 1), referenced_slice_distance_mm=ref_d))
    for c in out:
        score_candidate(c, finding)
    return sorted(out, key=lambda c: -c.score)


def score_candidate(c: Candidate, f: Finding) -> None:
    """Transparent heuristic prior + hard-constraint check. Claude sees all of it."""
    s: dict[str, float] = {}
    v: list[str] = []
    if f.laterality in ("right", "left"):
        if c.laterality == f.laterality:
            s["laterality"] = 1.0
        elif c.laterality == "midline":
            s["laterality"] = 0.4
        else:
            s["laterality"] = 0.0
            v.append(f"laterality {c.laterality} contradicts report ({f.laterality})")
    else:
        s["laterality"] = 0.5

    if f.organ == "lung":
        s["organ"] = min(1.0, c.inside_lung_fraction / 0.5)
        if c.inside_lung_fraction < 0.1 and c.infradiaphragmatic:
            v.append("candidate is infradiaphragmatic but finding is pulmonary")
    elif f.organ in ("liver", "kidney", "pancreas", "spleen", "adrenal"):
        s["organ"] = 1.0 if (c.infradiaphragmatic or c.inside_lung_fraction < 0.05) else 0.2
        if c.inside_lung_fraction > 0.4:
            v.append("candidate is surrounded by lung but finding is abdominal")
    else:
        s["organ"] = 0.5
    if c.core_hu > 300 and f.attenuation not in ("calcified", "hyperdense"):
        v.append(f"core {c.core_hu:.0f} HU suggests bone/calcification")

    if f.size_mm:
        rep = max(f.size_mm)
        cand = max(c.extent_mm)
        ratio = cand / rep
        s["size"] = float(np.exp(-abs(np.log(ratio)) / np.log(1.5)))
        if ratio > 2.5 or ratio < 0.4:
            v.append(f"size {cand:.0f} mm vs reported {rep:.0f} mm")
    else:
        s["size"] = 0.5

    delta = c.core_hu - c.shell_hu if np.isfinite(c.shell_hu) else 0.0
    if f.attenuation in ("hypodense", "cystic") and delta > 30:
        v.append(f"candidate is hyperdense ({delta:+.0f} HU vs surroundings) but finding is {f.attenuation}")
    if f.attenuation in ("soft_tissue", "hyperdense") and c.core_hu < -500:
        v.append(f"candidate core is air density ({c.core_hu:.0f} HU) but finding is {f.attenuation}")
    if f.attenuation in ("hypodense", "cystic", "fat", "ground_glass"):
        s["attenuation"] = float(np.clip(-delta / 40.0, 0, 1))
    elif f.attenuation in ("soft_tissue", "hyperdense", "calcified"):
        s["attenuation"] = float(np.clip(delta / 40.0, 0, 1)) if f.organ != "lung" else float(c.core_hu > -300)
    else:
        s["attenuation"] = 0.5
    s["image_reference"] = (float(np.exp(-c.referenced_slice_distance_mm / 20.0))
                            if c.referenced_slice_distance_mm is not None else 0.5)
    s["detector"] = float(c.mean_confidence * min(1.0, c.n_supporting_slices / 3) *
                          (0.5 + 0.5 * c.matches_description_votes))
    weights = {"laterality": 0.2, "organ": 0.2, "size": 0.2, "attenuation": 0.1, "image_reference": 0.15,
               "detector": 0.15}
    c.score = round(sum(weights[k] * s[k] for k in weights), 3)
    c.score_breakdown = {k: round(val, 3) for k, val in s.items()}
    c.hard_violations = v
