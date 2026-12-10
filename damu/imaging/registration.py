"""Diagnostic CT -> planning CT registration (rigid, optional B-spline deformable)."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk

from damu.io.dicom_io import CTSeries

log = logging.getLogger(__name__)


@dataclass
class RegistrationResult:
    transform: sitk.Transform  # maps planning (fixed) physical points -> diagnostic (moving) points
    metric_value: float
    ncc_body: float  # normalised cross-correlation inside planning body mask after alignment
    kind: str
    stop_condition: str


REG_SPACING_MM = 2.5  # rigid alignment needs anatomy, not fine detail; also bounds time and memory
SEARCH_SPACING_MM = 5.0


def _small(img: sitk.Image, spacing: float) -> sitk.Image:
    """Clamp to [-1000, 1500] HU, smooth, resample to isotropic `spacing` (same origin and direction)."""
    img = sitk.Clamp(sitk.Cast(img, sitk.sitkFloat32), lowerBound=-1000.0, upperBound=1500.0)
    size = [max(8, int(round(n * sp / spacing))) for n, sp in zip(img.GetSize(), img.GetSpacing(), strict=True)]
    img = sitk.SmoothingRecursiveGaussian(img, spacing / 2)
    return sitk.Resample(img, size, sitk.Transform(), sitk.sitkLinear, img.GetOrigin(), [spacing] * 3,
                         img.GetDirection(), -1000.0)


def _body(img: sitk.Image) -> sitk.Image:
    """Body mask INCLUDING the lungs: tissue above -400 HU, holes filled slice by slice (lungs, airways)."""
    from scipy import ndimage

    arr = sitk.GetArrayFromImage(img) > -400
    for k in range(arr.shape[0]):
        arr[k] = ndimage.binary_fill_holes(arr[k])
    out = sitk.GetImageFromArray(arr.astype(np.uint8))
    out.CopyInformation(img)
    return out


def _ncc(fixed: sitk.Image, moving: sitk.Image, tx: sitk.Transform, mask: np.ndarray) -> float:
    res = sitk.Resample(moving, fixed, tx, sitk.sitkLinear, -1000.0)
    f = sitk.GetArrayViewFromImage(fixed)[mask]
    m = sitk.GetArrayViewFromImage(res)[mask]
    f = f - f.mean()
    m = m - m.mean()
    denom = np.sqrt((f * f).sum() * (m * m).sum())
    return float((f * m).sum() / denom) if denom > 0 else 0.0


def _overlap(fixed: sitk.Image, moving: sitk.Image, tx: sitk.Transform, mask: np.ndarray) -> float:
    """Fraction of the fixed body that maps inside the moving image's field of view."""
    ones = sitk.Image(moving.GetSize(), sitk.sitkUInt8) + 1
    ones.CopyInformation(moving)
    inside = sitk.GetArrayViewFromImage(sitk.Resample(ones, fixed, tx, sitk.sitkNearestNeighbor, 0))
    return float(inside[mask].mean()) if mask.any() else 0.0


def _exhaustive(fixed, moving, mask, start: sitk.Euler3DTransform, steps: list[int], step_mm: float):
    """Grid search over translations only (rotations fixed), scored by normalised correlation."""
    r = sitk.ImageRegistrationMethod()
    r.SetMetricAsCorrelation()
    r.SetMetricFixedMask(mask)
    r.SetInterpolator(sitk.sitkLinear)
    r.SetOptimizerAsExhaustive(numberOfSteps=[0, 0, 0, *steps], stepLength=1.0)
    r.SetOptimizerScales([1.0, 1.0, 1.0, step_mm, step_mm, step_mm])
    r.SetInitialTransform(sitk.Euler3DTransform(start), inPlace=True)
    best: dict = {"metric": np.inf, "params": None}

    def track():  # the exhaustive optimizer reports every grid point; keep the best one
        if r.GetMetricValue() < best["metric"]:
            best["metric"], best["params"] = r.GetMetricValue(), r.GetOptimizerPosition()

    r.AddCommand(sitk.sitkIterationEvent, track)
    r.Execute(fixed, moving)
    out = sitk.Euler3DTransform(start)
    out.SetParameters(best["params"])
    return out, float(best["metric"])


def register(planning: CTSeries, diag: CTSeries, planning_body: np.ndarray | None = None, *,
             deformable: bool = False, seed: int = 42) -> RegistrationResult:
    """Rigid (optionally + B-spline) alignment of the diagnostic CT onto the planning CT.

    Built for real scans, where the patient lies differently and the scanned length differs:
      1. low-resolution copies (5 mm and 2.5 mm) so time and memory do not grow with the scan size;
      2. several starting guesses (scanner coordinates, image centres, body centres of mass);
      3. a grid search over the table shift - along the body first (+-100 mm), then sideways (+-25 mm);
      4. rigid refinement (rotation + translation) with mutual information at 2.5 mm.
    """
    F5, M5 = _small(planning.image, SEARCH_SPACING_MM), _small(diag.image, SEARCH_SPACING_MM)
    m5 = _body(F5)
    starts = {
        "scanner coordinates": sitk.Euler3DTransform(),
        "image centres": sitk.Euler3DTransform(sitk.CenteredTransformInitializer(
            F5, M5, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY)),
        "body centres": sitk.Euler3DTransform(sitk.CenteredTransformInitializer(
            F5 + 1000.0, M5 + 1000.0, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.MOMENTS)),
    }
    body5 = sitk.GetArrayViewFromImage(m5).astype(bool)
    best_tx, best_score, best_name = None, -np.inf, ""
    for name, st in starts.items():
        if _overlap(F5, M5, st, body5) < 0.1:  # scans do not overlap from this start: nothing to search
            log.info("registration start %-20s skipped (no overlap)", name)
            continue
        tz, _ = _exhaustive(F5, M5, m5, st, [0, 0, 20], SEARCH_SPACING_MM)  # along the body: +-100 mm
        txy, _ = _exhaustive(F5, M5, m5, tz, [5, 5, 0], SEARCH_SPACING_MM)  # sideways: +-25 mm
        # compare starts with an overlap-aware score: parts that fall outside the other scan count as air,
        # so a start that slid the scans apart cannot look good
        score = _ncc(F5, M5, txy, body5)
        log.info("registration start %-20s correlation %.3f", name, score)
        if score > best_score:
            best_tx, best_score, best_name = txy, score, name
    if best_tx is None:  # no start overlapped at all: fall back to the image centres
        best_tx, best_name = starts["image centres"], "image centres (fallback)"
    del F5, M5, m5

    F2, M2 = _small(planning.image, REG_SPACING_MM), _small(diag.image, REG_SPACING_MM)
    m2 = _body(F2)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=48)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.15, seed)
    reg.SetMetricFixedMask(m2)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=1e-3, numberOfIterations=300,
                                                 relaxationFactor=0.6, gradientMagnitudeTolerance=1e-6)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([2, 1])
    reg.SetSmoothingSigmasPerLevel([1.0, 0.0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(best_tx, inPlace=False)
    rigid = reg.Execute(F2, M2)
    metric = reg.GetMetricValue()
    stop = f"start: {best_name}; " + reg.GetOptimizerStopConditionDescription()
    tx: sitk.Transform = rigid
    kind = "rigid"
    if deformable:
        mesh = [max(2, int(n * sp / 60.0)) for n, sp in zip(F2.GetSize(), F2.GetSpacing(), strict=True)]
        bs = sitk.BSplineTransformInitializer(F2, mesh, order=3)
        dreg = sitk.ImageRegistrationMethod()
        dreg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=48)
        dreg.SetMetricSamplingStrategy(dreg.RANDOM)
        dreg.SetMetricSamplingPercentage(0.1, seed)
        dreg.SetMetricFixedMask(m2)
        dreg.SetInterpolator(sitk.sitkLinear)
        dreg.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5, numberOfIterations=60,
                                  maximumNumberOfCorrections=5, maximumNumberOfFunctionEvaluations=300)
        dreg.SetShrinkFactorsPerLevel([2, 1])
        dreg.SetSmoothingSigmasPerLevel([1.0, 0.0])
        dreg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        dreg.SetMovingInitialTransform(rigid)
        dreg.SetInitialTransform(bs, inPlace=True)
        dreg.Execute(F2, M2)
        composite = sitk.CompositeTransform(rigid)
        composite.AddTransform(bs)
        tx, kind, metric = composite, "rigid+bspline", dreg.GetMetricValue()
        stop += "; " + dreg.GetOptimizerStopConditionDescription()
    ncc = _ncc(F2, M2, tx, sitk.GetArrayViewFromImage(m2).astype(bool))
    log.info("registration %s: NCC(body, 2.5 mm) = %.3f", kind, ncc)
    return RegistrationResult(transform=tx, metric_value=float(metric), ncc_body=ncc, kind=kind, stop_condition=stop)


def transfer_mask(mask_diag: np.ndarray, diag: CTSeries, planning: CTSeries, res: RegistrationResult) -> np.ndarray:
    src = sitk.Cast(diag.mask_image(mask_diag), sitk.sitkFloat32)
    out = sitk.Resample(src, planning.image, res.transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    return sitk.GetArrayFromImage(out) >= 0.5


@dataclass
class LocalRefinement:
    result: RegistrationResult
    used: bool
    shift_mm: list[float]
    ncc_before: float
    ncc_after: float
    reason: str


def _crop_physical(img: sitk.Image, lo_mm: np.ndarray, hi_mm: np.ndarray) -> sitk.Image | None:
    """Crop an (axis-aligned) image to the physical box [lo_mm, hi_mm]."""
    corners = [np.array(img.TransformPhysicalPointToContinuousIndex((float(x), float(y), float(z))))
               for x in (lo_mm[0], hi_mm[0]) for y in (lo_mm[1], hi_mm[1]) for z in (lo_mm[2], hi_mm[2])]
    idx = np.array(corners)
    start = np.maximum(np.floor(idx.min(0)).astype(int), 0)
    stop = np.minimum(np.ceil(idx.max(0)).astype(int) + 1, np.array(img.GetSize()))
    if np.any(stop - start < 8):
        return None
    return sitk.RegionOfInterest(img, [int(v) for v in stop - start], [int(v) for v in start])


def refine_locally(planning: CTSeries, diag: CTSeries, res: RegistrationResult, region: np.ndarray, *,
                   context_mm: float = 10.0, max_shift_mm: float = 25.0, spacing: float = 1.5,
                   min_gain: float = 0.05, min_score: float = 0.5) -> LocalRefinement:
    """Tumour-centred match after the whole-body alignment.

    Breathing moves lung tumours relative to the bones, so a body-wide rigid match can leave the tumour
    centimetres off while the chest wall lines up perfectly. Like a therapist matching on the tumour, this
    takes the tumour's appearance from the diagnostic CT (the carried-over `region` plus `context_mm` of
    surroundings), slides it over the planning CT within `max_shift_mm`, and keeps the best normalised
    cross-correlation. It is used only if it beats the current position by `min_gain` and scores at least
    `min_score`.
    """
    from skimage.feature import match_template

    k, r, c = np.nonzero(region)
    lo_i = np.array([c.min(), r.min(), k.min()], float)
    hi_i = np.array([c.max(), r.max(), k.max()], float)
    pts = np.array([planning.image.TransformContinuousIndexToPhysicalPoint(tuple(v)) for v in (lo_i, hi_i)])
    t_lo, t_hi = pts.min(0) - context_mm, pts.max(0) + context_mm  # template box (planning coordinates)
    s_lo, s_hi = t_lo - max_shift_mm, t_hi + max_shift_mm  # search box
    size = [int(np.ceil((b - a) / spacing)) + 1 for a, b in zip(s_lo, s_hi, strict=True)]
    grid = sitk.Image(size, sitk.sitkFloat32)
    grid.SetSpacing([spacing] * 3)
    grid.SetOrigin([float(v) for v in s_lo])

    def onto_grid(img: sitk.Image, tx: sitk.Transform) -> np.ndarray:
        img = sitk.Clamp(sitk.Cast(img, sitk.sitkFloat32), lowerBound=-1000.0, upperBound=400.0)
        out = sitk.Resample(img, grid, tx, sitk.sitkLinear, -1000.0)
        return sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(out, spacing / 2))

    fixed = onto_grid(planning.image, sitk.Transform())
    warped = onto_grid(diag.image, res.transform)  # diagnostic CT seen through the whole-body alignment
    o = int(round(max_shift_mm / spacing))
    tz, ty, tx_ = warped.shape[0] - 2 * o, warped.shape[1] - 2 * o, warped.shape[2] - 2 * o
    if min(tz, ty, tx_) < 4:
        return LocalRefinement(res, False, [0.0, 0.0, 0.0], 0.0, 0.0, "tumour region too small")
    template = warped[o:o + tz, o:o + ty, o:o + tx_]
    if template.std() < 1e-3:
        return LocalRefinement(res, False, [0.0, 0.0, 0.0], 0.0, 0.0, "featureless tumour region")
    score = match_template(fixed, template)  # zero shift sits at index (o, o, o)
    before = float(score[o, o, o])
    best = np.unravel_index(int(np.argmax(score)), score.shape)
    after = float(score[best])
    shift_zyx = (np.array(best) - o) * spacing
    shift = [round(float(v), 2) for v in shift_zyx[::-1]]  # (x, y, z) mm: where the tumour moved to
    norm = float(np.linalg.norm(shift))
    if norm > max_shift_mm + 1e-6:
        return LocalRefinement(res, False, shift, before, after, f"shift {norm:.1f} mm exceeds {max_shift_mm} mm")
    if after < min_score or after < before + min_gain:
        return LocalRefinement(res, False, shift, before, after, "no clearly better tumour position")
    # planning point q now corresponds to the diagnostic point that the old transform gave for q - shift
    local = sitk.TranslationTransform(3, [-v for v in shift])
    composite = sitk.CompositeTransform(res.transform)
    composite.AddTransform(local)
    new = RegistrationResult(transform=composite, metric_value=res.metric_value, ncc_body=res.ncc_body,
                             kind=res.kind + "+tumour-match", stop_condition=res.stop_condition)
    log.info("tumour-centred match: shift %s mm, correlation %.3f -> %.3f", shift, before, after)
    return LocalRefinement(new, True, shift, before, after, "tumour found at a better-matching position")
