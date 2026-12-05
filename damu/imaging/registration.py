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


def _prep(img: sitk.Image) -> sitk.Image:
    return sitk.Clamp(sitk.Cast(img, sitk.sitkFloat32), lowerBound=-1000.0, upperBound=1500.0)


def _ncc(fixed: sitk.Image, moving: sitk.Image, tx: sitk.Transform, mask: np.ndarray) -> float:
    res = sitk.Resample(moving, fixed, tx, sitk.sitkLinear, -1000.0)
    f = sitk.GetArrayViewFromImage(fixed)[mask]
    m = sitk.GetArrayViewFromImage(res)[mask]
    f = f - f.mean()
    m = m - m.mean()
    denom = np.sqrt((f * f).sum() * (m * m).sum())
    return float((f * m).sum() / denom) if denom > 0 else 0.0


def register(planning: CTSeries, diag: CTSeries, planning_body: np.ndarray, *, deformable: bool = False,
             seed: int = 42) -> RegistrationResult:
    fixed, moving = _prep(planning.image), _prep(diag.image)
    fixed_mask = planning.mask_image(planning_body)

    # Initialise on centres of mass of the bodies (air = 0 weight).
    init = sitk.CenteredTransformInitializer(
        sitk.Cast(fixed + 1000.0, sitk.sitkFloat32), sitk.Cast(moving + 1000.0, sitk.sitkFloat32),
        sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.MOMENTS)

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=48)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.08, seed)
    reg.SetMetricFixedMask(fixed_mask)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=1e-3, numberOfIterations=300,
                                                 relaxationFactor=0.6, gradientMagnitudeTolerance=1e-6)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2.0, 1.0, 0.0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(init, inPlace=False)
    rigid = reg.Execute(fixed, moving)
    rigid_metric = reg.GetMetricValue()
    stop = reg.GetOptimizerStopConditionDescription()
    log.info("rigid registration: metric=%.4f (%s)", rigid_metric, stop)

    tx: sitk.Transform = rigid
    kind, metric = "rigid", rigid_metric
    if deformable:
        mesh = [max(2, int(s * sp / 60.0)) for s, sp in zip(fixed.GetSize(), fixed.GetSpacing(), strict=False)]
        bs = sitk.BSplineTransformInitializer(fixed, mesh, order=3)
        dreg = sitk.ImageRegistrationMethod()
        dreg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=48)
        dreg.SetMetricSamplingStrategy(dreg.RANDOM)
        dreg.SetMetricSamplingPercentage(0.05, seed)
        dreg.SetMetricFixedMask(fixed_mask)
        dreg.SetInterpolator(sitk.sitkLinear)
        dreg.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5, numberOfIterations=60,
                                  maximumNumberOfCorrections=5, maximumNumberOfFunctionEvaluations=300)
        dreg.SetShrinkFactorsPerLevel([4, 2])
        dreg.SetSmoothingSigmasPerLevel([2.0, 1.0])
        dreg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        dreg.SetMovingInitialTransform(rigid)
        dreg.SetInitialTransform(bs, inPlace=True)
        dreg.Execute(fixed, moving)
        composite = sitk.CompositeTransform(rigid)
        composite.AddTransform(bs)
        tx, kind, metric = composite, "rigid+bspline", dreg.GetMetricValue()
        stop = dreg.GetOptimizerStopConditionDescription()

    ncc = _ncc(fixed, moving, tx, planning_body)
    log.info("registration %s: NCC(body)=%.3f", kind, ncc)
    return RegistrationResult(transform=tx, metric_value=float(metric), ncc_body=ncc, kind=kind,
                              stop_condition=stop)


def transfer_mask(mask_diag: np.ndarray, diag: CTSeries, planning: CTSeries, res: RegistrationResult) -> np.ndarray:
    src = sitk.Cast(diag.mask_image(mask_diag), sitk.sitkFloat32)
    out = sitk.Resample(src, planning.image, res.transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    return sitk.GetArrayFromImage(out) >= 0.5
