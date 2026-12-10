"""Turn the public RIDER Lung CT test/retest data into Damu cases.

Dataset: RIDER-LungCT-Seg (TCIA, CC BY 3.0). Each NSCLC patient was scanned twice minutes apart ("test" and
"retest", getting off and back on the table), and a radiation oncologist delineated the GTV on both scans.
Wee L, Aerts H, Kalendralis P, Dekker A (2020), doi:10.7937/tcia.2020.jit9grk8

Mapping onto Damu's inputs
    test CT                  -> diagnostic ("radiologist's") CT
    retest CT                -> planning CT                       (its GTV is hidden: answer key only)
    test GTV                 -> used ONLY to write the radiology-style report (side, lung zone, size, image no.)
The dataset contains no radiology reports, so the report is constructed the way a radiologist describes a
measured lesion on the first scan. Nothing from the retest scan or its contour ever reaches the pipeline.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

from damu.imaging.anatomy import compute_anatomy, laterality_at
from damu.io.dicom_io import CTSeries, load_ct_series
from damu.io.rtstruct import read_rtstruct_masks

log = logging.getLogger(__name__)
CITATION = ("Wee L, Aerts H, Kalendralis P, Dekker A. RIDER Lung CT Segmentation Labels from: Decoding tumour "
            "phenotype by noninvasive imaging using a quantitative radiomics approach. The Cancer Imaging Archive, "
            "2020. doi:10.7937/tcia.2020.jit9grk8 (CC BY 3.0)")


@dataclass
class RiderPatient:
    patient_id: str
    test_ct: Path
    retest_ct: Path
    test_rs: Path
    retest_rs: Path


def _series_dir_index(raw: Path) -> dict[str, Path]:
    """SeriesInstanceUID -> folder holding that series (idc-index stores one series per folder)."""
    out: dict[str, Path] = {}
    for f in raw.rglob("*.dcm"):
        if f.parent in out.values():
            continue
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=["SeriesInstanceUID"])
        except Exception:  # noqa: S112 - non-DICOM files are skipped
            continue
        out.setdefault(str(ds.SeriesInstanceUID), f.parent)
    return out


def discover(raw: str | Path) -> list[RiderPatient]:
    raw = Path(raw)
    series_dir = _series_dir_index(raw)
    found: dict[str, dict[str, Path]] = {}
    for f in raw.rglob("*.dcm"):
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
        except Exception:  # noqa: S112
            continue
        if getattr(ds, "Modality", "") != "RTSTRUCT":
            continue
        kind = str(getattr(ds, "SeriesDescription", "")).strip().upper()
        if kind not in ("TEST", "RETEST"):
            continue
        ref = ds.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0].RTReferencedSeriesSequence[0]
        ct_dir = series_dir.get(str(ref.SeriesInstanceUID))
        if ct_dir is None:
            log.warning("%s %s: referenced CT series not downloaded", ds.PatientID, kind)
            continue
        p = found.setdefault(str(ds.PatientID), {})
        p[f"{kind.lower()}_rs"], p[f"{kind.lower()}_ct"] = f, ct_dir
    return [RiderPatient(pid, d["test_ct"], d["retest_ct"], d["test_rs"], d["retest_rs"])
            for pid, d in sorted(found.items()) if len(d) == 4]


def _gtv(rs: Path, ct: CTSeries) -> tuple[str, np.ndarray]:
    """The radiation oncologist's MANUAL GTV. RIDER files also hold an automatic GTV ("_auto"), which must
    never be used: grading against it would compare Damu with another algorithm, not a doctor."""
    masks = read_rtstruct_masks(rs, ct)
    manual = [n for n in masks if "gtv" in n.lower() and n.lower().endswith("_man")]
    if len(manual) != 1:
        raise ValueError(f"{rs}: expected exactly one manual GTV ROI (*_man), found {sorted(masks)}")
    name = manual[0]
    if not masks[name].any():
        raise ValueError(f"{rs}: ROI {name} is empty")
    return name, masks[name]


def _lung_zone(ct: CTSeries, lungs: np.ndarray, gtv: np.ndarray, side: str) -> str:
    """Upper / lower zone of the lung from the tumour's height within that lung (as a radiologist would say)."""
    k = np.nonzero(gtv)[0].mean()
    ks = np.nonzero(lungs.any(axis=(1, 2)))[0]
    lo, hi = ks.min(), ks.max()
    up = ct.image.GetDirection()[8] > 0  # True when slice index increases toward the head
    frac = (k - lo) / max(hi - lo, 1)
    frac = frac if up else 1 - frac  # 0 = lung base, 1 = apex
    if side == "right" and 0.4 <= frac < 0.55:
        return "right middle lobe region"
    return f"{side} {'upper' if frac >= 0.5 else 'lower'} lobe"


def build_report(ct: CTSeries, gtv: np.ndarray, patient_id: str) -> tuple[str, dict]:
    anat = compute_anatomy(ct)
    k, r, c = np.nonzero(gtv)
    centroid = ct.physical(k.mean(), r.mean(), c.mean())
    side = laterality_at(ct, anat, centroid)
    if side not in ("left", "right"):
        side = "right" if centroid[0] < 0 else "left"
    zone = _lung_zone(ct, anat.lungs, gtv, side)
    sx, sy, sz = ct.spacing
    dims_cm = [round((np.ptp(c) + 1) * sx / 10, 1), round((np.ptp(r) + 1) * sy / 10, 1),
               round((np.ptp(k) + 1) * sz / 10, 1)]
    kc = int(round(k.mean()))
    image_no = ct.slices[kc].instance_number
    series_no = getattr(ct.header, "SeriesNumber", None)
    facts = {"side": side, "zone": zone, "dims_cm": dims_cm, "image_number": image_no, "series_number": series_no}
    text = f"""RADIOLOGY REPORT (constructed for testing)
Patient ID: {patient_id}
Exam: CT CHEST
CLINICAL HISTORY: Non-small cell lung cancer, staging.
TECHNIQUE: Axial CT of the chest.
FINDINGS:
Lungs: There is a {dims_cm[0]} x {dims_cm[1]} x {dims_cm[2]} cm soft tissue mass in the {zone} (series {series_no}, image {image_no}), consistent with the known primary lung malignancy.
Mediastinum: No additional findings described.
IMPRESSION:
1. {max(dims_cm)} cm {zone} mass, consistent with primary non-small cell lung carcinoma.

Note: RIDER Lung CT has no radiology reports. This report was written from the radiation oncologist's outline
on the first (test) scan only - side, lung zone, size and image number - the way a radiologist describes a
measured lesion. Source data: {CITATION}
"""
    return text, facts


def prepare_case(p: RiderPatient, out: str | Path) -> dict:
    out = Path(out)
    gt = out / "ground_truth"
    gt.mkdir(parents=True, exist_ok=True)
    test, retest = load_ct_series(p.test_ct), load_ct_series(p.retest_ct)
    test_name, test_gtv = _gtv(p.test_rs, test)
    retest_name, retest_gtv = _gtv(p.retest_rs, retest)
    report, facts = build_report(test, test_gtv, p.patient_id)
    (out / "report.txt").write_text(report)
    sitk.WriteImage(test.mask_image(test_gtv), str(gt / "gtv_diag.nii.gz"), useCompression=True)
    sitk.WriteImage(retest.mask_image(retest_gtv), str(gt / "gtv_planning.nii.gz"), useCompression=True)
    vox = float(np.prod(retest.spacing)) / 1000
    info = {"patient_id": p.patient_id, "diag_ct": str(p.test_ct.resolve()), "planning_ct": str(p.retest_ct.resolve()),
            "roi_test": test_name, "roi_retest": retest_name, "report_facts": facts,
            "gtv_volume_cc_planning": round(float(retest_gtv.sum()) * vox, 2),
            "diag_shape": list(test.array.shape), "planning_shape": list(retest.array.shape),
            "diag_spacing": [round(v, 3) for v in test.spacing], "planning_spacing": [round(v, 3) for v in retest.spacing],
            "same_frame_of_reference": test.frame_of_reference_uid == retest.frame_of_reference_uid,
            "citation": CITATION}
    (out / "case.json").write_text(json.dumps(info, indent=2))
    return info


def prepare_all(raw: str | Path, out: str | Path) -> list[dict]:
    pts = discover(raw)
    if not pts:
        raise ValueError(f"no complete RIDER test/retest patients under {raw}")
    return [prepare_case(p, Path(out) / p.patient_id) for p in pts]
