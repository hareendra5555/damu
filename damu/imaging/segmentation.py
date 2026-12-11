"""Deterministic 3D lesion delineation seeded by fused (report + image model) localisation.

LLMs are good at *finding and identifying* a lesion; they are not reliable at drawing a boundary to
millimetre precision. Boundaries are therefore computed here from the CT intensities, constrained by
the fused localisation (centre, extent, report size, attenuation).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from damu.io.dicom_io import CTSeries


@dataclass
class SegmentationResult:
    mask: np.ndarray
    ok: bool
    stats: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _ellipsoid(shape, center_idx, semi_vox) -> np.ndarray:
    kk, rr, cc = np.ogrid[: shape[0], : shape[1], : shape[2]]
    d = (((kk - center_idx[0]) / semi_vox[0]) ** 2 + ((rr - center_idx[1]) / semi_vox[1]) ** 2
         + ((cc - center_idx[2]) / semi_vox[2]) ** 2)
    return d


def _ball(radius_vox: np.ndarray) -> np.ndarray:
    r = np.maximum(np.ceil(radius_vox).astype(int), 0)
    kk, rr, cc = np.ogrid[-r[0]: r[0] + 1, -r[1]: r[1] + 1, -r[2]: r[2] + 1]
    rv = np.maximum(radius_vox, 1e-6)
    return (kk / rv[0]) ** 2 + (rr / rv[1]) ** 2 + (cc / rv[2]) ** 2 <= 1.0


def mask_extent_mm(mask: np.ndarray, ct: CTSeries) -> np.ndarray:
    """Axis-aligned extent (x, y, z) in mm of a mask."""
    if not mask.any():
        return np.zeros(3)
    k, r, c = np.nonzero(mask)
    sx, sy, sz = ct.spacing
    return np.array([(np.ptp(c) + 1) * sx, (np.ptp(r) + 1) * sy, (np.ptp(k) + 1) * sz])


def max_axial_diameter_mm(mask: np.ndarray, ct: CTSeries) -> float:
    from skimage import measure

    best = 0.0
    sx, sy, _ = ct.spacing
    for k in np.nonzero(mask.any(axis=(1, 2)))[0]:
        for p in measure.regionprops(measure.label(mask[k])):
            pts = p.coords * np.array([sy, sx])
            if len(pts) > 400:
                pts = pts[np.linspace(0, len(pts) - 1, 400).astype(int)]
            d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)).max() + min(sx, sy)
            best = max(best, float(d))
    return best


def segment_lesion(ct: CTSeries, center_mm, extent_mm, *, reported_size_mm: list[float] | None = None,
                   allowed: np.ndarray | None = None, margin: float = 1.35) -> SegmentationResult:
    """Two-class intensity delineation inside an ellipsoidal search region around the seed.

    center_mm / extent_mm come from the fused localisation; reported_size_mm (from the report)
    widens the search region if the image model's box was too tight.
    """
    warnings: list[str] = []
    spacing_kji = np.array(ct.spacing[::-1])  # (z, y, x) mm
    center_idx = ct.index(center_mm)
    ext = np.asarray(extent_mm, float)  # (x,y,z)
    if reported_size_mm:
        rep = float(max(reported_size_mm))
        ext = np.maximum(ext, rep * 0.8)  # never search smaller than ~ the reported lesion
    semi_mm_xyz = ext / 2 * margin + 3.0
    semi_vox = semi_mm_xyz[::-1] / spacing_kji  # (k, r, c)

    lo = np.maximum(np.floor(center_idx - semi_vox * 1.7).astype(int), 0)
    hi = np.minimum(np.ceil(center_idx + semi_vox * 1.7).astype(int) + 1, ct.array.shape)
    if np.any(hi - lo < 2):
        return SegmentationResult(np.zeros(ct.array.shape, bool), False, {}, ["seed outside image"])
    sub = ct.array[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    sm = ndimage.median_filter(sub, size=3)
    sm = ndimage.gaussian_filter(sm, sigma=np.clip(0.8 / spacing_kji, 0.3, 1.0))
    c_local = center_idx - lo

    d = _ellipsoid(sub.shape, c_local, semi_vox)
    region = d <= 1.0
    if allowed is not None:
        region &= allowed[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    core_semi = np.maximum(semi_vox / margin * 0.35, 1.0)
    core = _ellipsoid(sub.shape, c_local, core_semi) <= 1.0
    shell = (d > 1.0) & (d <= 1.6 ** 2)
    if core.sum() < 3 or shell.sum() < 10:
        return SegmentationResult(np.zeros(ct.array.shape, bool), False, {}, ["degenerate search region"])

    core_hu = float(np.median(sm[core]))
    bg_hu = float(np.median(sm[shell]))
    noise = float(1.4826 * np.median(np.abs(sub[shell] - np.median(sub[shell]))))
    contrast = core_hu - bg_hu
    thr = (core_hu + bg_hu) / 2.0
    if abs(contrast) < max(15.0, 2.0 * noise / 3):
        warnings.append(f"low lesion/background contrast ({contrast:.0f} HU)")
    cand = (sm >= thr) if contrast >= 0 else (sm <= thr)
    cand &= region

    # detach thin attachments (vessels/pleural tags), keep the component holding the seed core
    opened = ndimage.binary_opening(cand, structure=_ball(np.maximum(1.2 / spacing_kji, 0.6)))
    lab, n = ndimage.label(opened if opened[core].any() else cand)
    if n == 0:
        return SegmentationResult(np.zeros(ct.array.shape, bool), False,
                                  {"core_hu": core_hu, "background_hu": bg_hu}, warnings + ["no component"])
    hits = np.bincount(lab[core & (lab > 0)], minlength=n + 1)
    hits[0] = 0
    keep = int(np.argmax(hits)) if hits.max() > 0 else int(np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    seg = lab == keep
    seg = ndimage.binary_closing(seg, structure=_ball(np.maximum(1.5 / spacing_kji, 0.6)), iterations=1)
    seg = ndimage.binary_fill_holes(seg)
    for k in range(seg.shape[0]):
        seg[k] = ndimage.binary_fill_holes(seg[k])
    seg &= region

    touches = (seg & (d > 0.85)).sum() / max(seg.sum(), 1)
    if touches > 0.25:
        warnings.append("segmentation fills the search region boundary (possible leakage/under-sized box)")

    full = np.zeros(ct.array.shape, bool)
    full[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = seg
    vol_cc = float(full.sum() * np.prod(spacing_kji) / 1000.0)
    stats = {"core_hu": round(core_hu, 1), "background_hu": round(bg_hu, 1), "noise_hu": round(noise, 1),
             "threshold_hu": round(thr, 1), "contrast_hu": round(contrast, 1), "volume_cc": round(vol_cc, 2),
             "boundary_fraction": round(float(touches), 3)}
    return SegmentationResult(full, bool(full.sum() > 0), stats, warnings)


def refine_on_planning(planning: CTSeries, prior: np.ndarray, *, margin_mm: float = 5.0,
                       min_cnr: float = 3.0) -> SegmentationResult:
    """Re-delineate the transferred contour on the planning CT itself.

    The prior (registered diagnostic contour) limits the search to prior dilated by margin_mm; the
    refined result is only accepted if it agrees with the prior (it would otherwise indicate
    registration error, a contrast-phase difference, or interval change - all of which need a human).
    """
    if not prior.any():
        return SegmentationResult(prior, False, {}, ["empty prior"])
    spacing_kji = np.array(planning.spacing[::-1])
    allowed = ndimage.binary_dilation(prior, structure=_ball(margin_mm / spacing_kji))
    k, r, c = np.nonzero(prior)
    center_idx = np.array([k.mean(), r.mean(), c.mean()])
    center_mm = planning.physical(*center_idx)
    ext = mask_extent_mm(prior, planning)
    res = segment_lesion(planning, center_mm, ext, reported_size_mm=None, allowed=allowed, margin=1.25)
    if not res.ok:
        return res
    inter = (res.mask & prior).sum()
    dice = 2 * inter / (res.mask.sum() + prior.sum())
    ratio = res.mask.sum() / prior.sum()
    cnr = abs(res.stats.get("contrast_hu", 0.0)) / max(res.stats.get("noise_hu", 1.0), 1.0)
    res.stats.update({"dice_vs_prior": round(float(dice), 3), "volume_ratio_vs_prior": round(float(ratio), 3),
                      "cnr": round(float(cnr), 2)})
    if cnr < min_cnr:
        # e.g. non-contrast planning CT of a liver lesion: the contrast-enhanced diagnostic CT is the
        # more trustworthy source of the boundary, so keep the registered contour.
        res.ok = False
        res.warnings.append(f"lesion poorly conspicuous on planning CT (CNR {cnr:.1f} < {min_cnr}); "
                            "registered diagnostic contour kept")
    elif dice < 0.7 or not (0.6 <= ratio <= 1.6):
        res.ok = False
        res.warnings.append(f"planning-CT refinement disagrees with registered prior (Dice {dice:.2f}, "
                            f"volume ratio {ratio:.2f}); prior kept")
    return res


def fuse_with_learned_core(ct: CTSeries, prior: np.ndarray, prob: np.ndarray, lo, hi, *, core_thr: float = 0.5,
                           agree_mm: float = 4.0, rim_mm: float = 2.0, air_hu: float = -600.0,
                           min_core_fraction: float = 0.05, weak_core_fraction: float = 0.25) -> SegmentationResult:
    """Combine two independent delineations of the same lesion.

    `prob` is a learned lesion probability on the crop [lo, hi) of `ct` (see damu.imaging.nodule_net); `prior` is
    a full-size mask from the other source (intensity rules on this scan, or a contour registered from the other
    scan). On real scans the learned core is very specific but conservative, while the prior is more complete
    but leaks into vessels, collapsed lung and chest wall. So:

      1. core  = learned probability >= core_thr, components touching the prior (same lesion, not a second one)
      2. agree = prior voxels within agree_mm of the core (the prior is trusted only close to the core)
      3. rim   = non-air voxels within rim_mm of the core (partial-volume edge a clinician includes)

    Returns ok=False (and the prior unchanged) when the learned model does not see the lesion the prior marks
    (core < min_core_fraction of the prior): the caller must treat that as a disagreement, not silently pick one.
    When it sees only a small part (core < weak_core_fraction of the prior) the prior is also kept, with a
    warning: trimming the prior down to a fragment would be worse than either method alone.
    """
    lo, hi = np.asarray(lo), np.asarray(hi)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))
    spacing_kji = np.array(ct.spacing[::-1])
    vox_cc = float(np.prod(spacing_kji) / 1000.0)
    p_crop = prior[sl]
    stats: dict = {"prior_cc": round(float(prior.sum() * vox_cc), 2)}
    if not p_crop.any():
        return SegmentationResult(prior, False, stats, ["prior lies outside the learned model's crop"])
    near_prior = ndimage.binary_dilation(p_crop, structure=_ball(agree_mm / spacing_kji))
    lab, n = ndimage.label(prob >= core_thr)
    keep = np.unique(lab[near_prior & (lab > 0)])
    core = np.isin(lab, keep) if len(keep) else np.zeros_like(p_crop)
    stats["learned_core_cc"] = round(float(core.sum() * vox_cc), 2)
    if core.sum() < max(min_core_fraction * p_crop.sum(), 3):
        return SegmentationResult(prior, False, stats, ["learned lesion model found no lesion where the other "
                                                        "method drew one"])
    if core.sum() < weak_core_fraction * p_crop.sum():
        stats["weak_support"] = True
        return SegmentationResult(prior, False, stats, ["learned lesion model outlines only a small part of this "
                                                        "lesion; the other method's contour is kept unchanged - "
                                                        "check the edges"])
    dist = ndimage.distance_transform_edt(~core, sampling=spacing_kji)
    hu = ct.array[sl]
    fused = core | (p_crop & (dist <= agree_mm)) | ((hu > air_hu) & (dist <= rim_mm))
    lab2, _ = ndimage.label(fused)
    fused = np.isin(lab2, np.unique(lab2[core]))
    fused = ndimage.binary_closing(fused, structure=_ball(np.maximum(1.5 / spacing_kji, 0.6)))
    for k in range(fused.shape[0]):
        fused[k] = ndimage.binary_fill_holes(fused[k])
    inter = float((core & p_crop).sum())
    stats.update({
        "agreement_dice": round(2 * inter / max(1.0, float(core.sum() + p_crop.sum())), 3),
        "prior_kept_fraction": round(float((p_crop & fused).sum() / max(1, p_crop.sum())), 3),
        "fused_cc": round(float(fused.sum() * vox_cc), 2)})
    full = np.zeros(ct.array.shape, bool)
    full[sl] = fused
    warnings = []
    if stats["agreement_dice"] < 0.5:
        warnings.append(f"the two delineation methods disagree on the lesion's extent (overlap "
                        f"{stats['agreement_dice']:.2f}); check the edges")
    return SegmentationResult(full, True, stats, warnings)
