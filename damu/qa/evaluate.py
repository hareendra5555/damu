"""Geometric evaluation of a predicted RTSTRUCT against a reference mask (phantom ground truth or an
expert contour)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from damu.io.dicom_io import CTSeries, load_ct_series
from damu.io.rtstruct import read_rtstruct_masks


def reference_on_grid(ct: CTSeries, ref_path: str | Path) -> np.ndarray:
    ref = sitk.ReadImage(str(ref_path))
    ref = sitk.Resample(ref, ct.image, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    return sitk.GetArrayFromImage(ref) > 0


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask)


def compare(pred: np.ndarray, ref: np.ndarray, spacing_xyz) -> dict:
    sp = np.asarray(spacing_xyz)[::-1]
    inter = (pred & ref).sum()
    dice = 2 * inter / max(pred.sum() + ref.sum(), 1)
    out = {"dice": round(float(dice), 4),
           "volume_pred_cc": round(float(pred.sum() * sp.prod() / 1000), 3),
           "volume_ref_cc": round(float(ref.sum() * sp.prod() / 1000), 3)}
    if pred.any() and ref.any():
        dt_ref = ndimage.distance_transform_edt(~_surface(ref), sampling=sp)
        dt_pred = ndimage.distance_transform_edt(~_surface(pred), sampling=sp)
        d = np.concatenate([dt_ref[_surface(pred)], dt_pred[_surface(ref)]])
        out["hd95_mm"] = round(float(np.percentile(d, 95)), 2)
        out["msd_mm"] = round(float(d.mean()), 2)
        cp = np.array(np.nonzero(pred)).mean(1) * sp
        cr = np.array(np.nonzero(ref)).mean(1) * sp
        out["centroid_error_mm"] = round(float(np.linalg.norm(cp - cr)), 2)
    return out


def evaluate_rtstruct(rtstruct: str | Path, planning_dir: str | Path, reference_mask: str | Path,
                      roi_name: str | None = None) -> dict:
    ct = load_ct_series(planning_dir)
    masks = read_rtstruct_masks(rtstruct, ct)
    if not masks:
        raise ValueError("RTSTRUCT has no ROIs")
    name = roi_name or next(iter(masks))
    return {"roi": name, **compare(masks[name], reference_on_grid(ct, reference_mask), ct.spacing)}
