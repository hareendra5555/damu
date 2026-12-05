"""Synthetic test-patient generator.

Produces, for one virtual patient:
  diag_ct/         diagnostic CT (radiology department, IV contrast, scanner A geometry)
  planning_ct/     RT planning CT (different study, frame of reference, pose, FOV, spacing,
                   no contrast, more noise)
  report.pdf       radiology report describing the target lesion AND a benign distractor
  ground_truth/    analytic GTV masks on both grids (NIfTI) + truth.json   (never read by
                   the pipeline - evaluation only)

The anatomy is analytic (ellipsoids/cylinders in a patient body frame, LPS mm). Each scan maps
body coordinates to its own scanner coordinates with a rigid transform, so ground truth on
any grid is exact.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import UID, CTImageStorage, ExplicitVRLittleEndian, generate_uid
from scipy.ndimage import gaussian_filter

DAMU_UID_ROOT = "1.2.826.0.1.3680043.10.1561."  # pydicom-style private root for test data


# --------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------
def rotation_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = (math.radians(a) for a in (rx_deg, ry_deg, rz_deg))
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


@dataclass
class ScanGeometry:
    """Axial scan grid plus the rigid mapping scanner = R @ body + t."""

    rows: int
    cols: int
    pixel_mm: float
    slice_mm: float
    z_top_body: float  # most superior slice centre, body frame
    n_slices: int
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def slice_positions_scanner(self) -> list[np.ndarray]:
        """Image position (top-left voxel centre) of each slice, scanner frame, superior first."""
        out = []
        fov_x = self.cols * self.pixel_mm
        fov_y = self.rows * self.pixel_mm
        # scanner frame is axis aligned; image centred on the scanner isocentre in x/y.
        z_top_scanner = (self.R @ np.array([0, 0, self.z_top_body]) + self.t)[2]
        for k in range(self.n_slices):
            out.append(
                np.array(
                    [
                        -fov_x / 2 + self.pixel_mm / 2,
                        -fov_y / 2 + self.pixel_mm / 2,
                        z_top_scanner - k * self.slice_mm,
                    ]
                )
            )
        return out

    def slice_points_body(self, k: int) -> np.ndarray:
        """(rows*cols, 3) body-frame coordinates of the voxel centres of slice k."""
        ipp = self.slice_positions_scanner()[k]
        jj, ii = np.meshgrid(np.arange(self.cols), np.arange(self.rows))
        x = ipp[0] + jj * self.pixel_mm
        y = ipp[1] + ii * self.pixel_mm
        q = np.stack([x.ravel(), y.ravel(), np.full(x.size, ipp[2])], axis=1)
        return (q - self.t) @ self.R  # R^T (q - t), row-vector form


# --------------------------------------------------------------------------------------
# Analytic anatomy
# --------------------------------------------------------------------------------------
def _ell(p, c, r):
    d = (p - np.asarray(c)) / np.asarray(r)
    return np.einsum("ij,ij->i", d, d)


def _lobulated(p, c, r, amp=0.10):
    """Lobulated ellipsoid: inside if |p_norm| <= 1 + amp * f(theta, phi)."""
    d = (p - np.asarray(c)) / np.asarray(r)
    rad = np.linalg.norm(d, axis=1)
    theta = np.arctan2(d[:, 1], d[:, 0])
    phi = np.arccos(np.clip(d[:, 2] / np.maximum(rad, 1e-9), -1, 1))
    return rad <= 1.0 + amp * np.sin(4 * theta) * np.cos(3 * phi)


@dataclass
class Lesion:
    name: str
    center: tuple[float, float, float]
    radii: tuple[float, float, float]
    hu_contrast: float
    hu_plain: float
    lobulation: float = 0.0
    is_target: bool = True

    def inside(self, p):
        if self.lobulation > 0:
            return _lobulated(p, self.center, self.radii, self.lobulation)
        return _ell(p, self.center, self.radii) <= 1.0


CASES: dict[str, list[Lesion]] = {
    "lung": [
        Lesion("primary_rll_mass", (-82.0, 30.0, -5.0), (16.0, 14.0, 15.0), 55.0, 38.0, 0.10, True),
        Lesion("lul_benign_nodule", (68.0, -15.0, 85.0), (3.5, 3.5, 3.5), 15.0, 10.0, 0.0, False),
    ],
    "liver": [
        Lesion("seg7_liver_mass", (-80.0, 30.0, -85.0), (22.0, 19.0, 20.0), 45.0, 36.0, 0.06, True),
        Lesion("seg3_simple_cyst", (0.0, -30.0, -75.0), (6.0, 6.0, 6.0), 5.0, 5.0, 0.0, False),
    ],
}


def anatomy_hu(p: np.ndarray, case: str, contrast: bool) -> tuple[np.ndarray, np.ndarray]:
    """HU at body-frame points p (N,3) and boolean mask of the target lesion."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    hu = np.full(len(p), -1000.0)

    outer = (x / 170) ** 2 + (y / 120) ** 2 <= 1
    inner = (x / 158) ** 2 + (y / 108) ** 2 <= 1
    hu[outer] = -100.0  # subcutaneous fat
    hu[inner] = 40.0  # muscle / soft tissue

    liver = _ell(p, (-55, 5, -70), (85, 75, 60)) <= 1
    hu[liver] = 110.0 if contrast else 58.0
    spleen = _ell(p, (90, 40, -55), (30, 40, 45)) <= 1
    hu[spleen] = 105.0 if contrast else 50.0
    aorta = ((x - 25) ** 2 + (y - 45) ** 2 <= 11**2) & inner
    hu[aorta] = 180.0 if contrast else 45.0
    heart = _ell(p, (12, -25, 0), (50, 45, 50)) <= 1

    rlung = _ell(p, (-72, 5, 35), (52, 72, 95)) <= 1
    llung = (_ell(p, (72, 5, 40), (50, 70, 90)) <= 1) & ~heart
    hu[rlung | llung] = -850.0
    hu[heart] = 120.0 if contrast else 45.0

    # ribs: thin elliptic shell, periodic in z, thoracic level only
    shell = ((x / 160) ** 2 + (y / 110) ** 2 <= 1) & ((x / 152) ** 2 + (y / 102) ** 2 > 1)
    ribs = shell & (np.mod(z + 200, 24) < 9) & (z > -60) & (z < 135) & (y < 80)
    hu[ribs] = 550.0
    # spine: vertebral bodies with discs, spinal canal
    vb = (x**2 + (y - 75) ** 2) <= 17**2
    disc = np.mod(z + 200, 30) < 6
    hu[vb & ~disc] = 350.0
    hu[vb & disc] = 80.0
    canal = (x**2 + (y - 100) ** 2) <= 8**2
    hu[canal] = 20.0

    target = np.zeros(len(p), bool)
    for les in CASES[case]:
        m = les.inside(p)
        hu[m] = les.hu_contrast if contrast else les.hu_plain
        if les.is_target:
            target |= m
    return hu, target


# --------------------------------------------------------------------------------------
# Volume synthesis + DICOM writing
# --------------------------------------------------------------------------------------
def synthesize(geom: ScanGeometry, case: str, contrast: bool, noise_sd: float, seed: int):
    vol = np.zeros((geom.n_slices, geom.rows, geom.cols), np.float32)
    gt = np.zeros_like(vol, dtype=bool)
    for k in range(geom.n_slices):
        hu, tgt = anatomy_hu(geom.slice_points_body(k), case, contrast)
        vol[k] = hu.reshape(geom.rows, geom.cols)
        gt[k] = tgt.reshape(geom.rows, geom.cols)
    # scanner point-spread function (anisotropic, in voxels) + quantum noise
    vol = gaussian_filter(vol, sigma=(0.5, 0.7, 0.7))
    rng = np.random.default_rng(seed)
    vol += rng.normal(0, noise_sd, vol.shape).astype(np.float32)
    return np.clip(vol, -1024, 3071), gt


def write_ct_series(vol, geom: ScanGeometry, out_dir: Path, *, patient: dict, study_uid, for_uid,
                    series_number: int, description: str, study_desc: str, contrast: bool,
                    manufacturer: str, study_date: str, flipped: bool = False) -> list[str]:
    """Write one CT series. flipped=True stores pixels with reversed rows and columns
    (ImageOrientationPatient [-1,0,0,0,-1,0], as many scanners do for prone patients); the physical
    geometry is identical, which makes it a pure test of orientation handling."""
    out_dir.mkdir(parents=True, exist_ok=True)
    series_uid = generate_uid(prefix=DAMU_UID_ROOT)
    positions = geom.slice_positions_scanner()
    sop_uids: list[str] = []
    for k in range(geom.n_slices):
        sop_uid = str(generate_uid(prefix=DAMU_UID_ROOT))
        sop_uids.append(sop_uid)
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = UID(sop_uid)
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.ImplementationClassUID = UID(DAMU_UID_ROOT + "1")
        ds = FileDataset(str(out_dir / f"CT_{k + 1:04d}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = sop_uid
        ds.PatientName = patient["name"]
        ds.PatientID = patient["id"]
        ds.PatientBirthDate = patient["dob"]
        ds.PatientSex = patient["sex"]
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = for_uid
        ds.PositionReferenceIndicator = ""
        ds.StudyDate = ds.SeriesDate = ds.ContentDate = study_date
        ds.StudyTime = ds.SeriesTime = ds.ContentTime = "101500"
        ds.StudyID = "1"
        ds.AccessionNumber = patient.get("accession", "")
        ds.ReferringPhysicianName = ""
        ds.StudyDescription = study_desc
        ds.SeriesDescription = description
        ds.Modality = "CT"
        ds.Manufacturer = manufacturer
        ds.SeriesNumber = series_number
        ds.InstanceNumber = k + 1
        ds.PatientPosition = "HFP" if flipped else "HFS"
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
        ipp = positions[k].copy()
        if flipped:  # first stored voxel is the opposite corner
            ipp[0] += (geom.cols - 1) * geom.pixel_mm
            ipp[1] += (geom.rows - 1) * geom.pixel_mm
        ds.ImagePositionPatient = [round(float(v), 4) for v in ipp]
        ds.ImageOrientationPatient = [-1, 0, 0, 0, -1, 0] if flipped else [1, 0, 0, 0, 1, 0]
        ds.SliceLocation = round(float(positions[k][2]), 4)
        ds.SliceThickness = geom.slice_mm
        ds.PixelSpacing = [geom.pixel_mm, geom.pixel_mm]
        ds.Rows, ds.Columns = geom.rows, geom.cols
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
        ds.PixelRepresentation = 1
        ds.RescaleIntercept = -1024
        ds.RescaleSlope = 1
        ds.RescaleType = "HU"
        ds.WindowCenter, ds.WindowWidth = 40, 400
        ds.KVP = 120
        ds.ContrastBolusAgent = "IV iohexol" if contrast else ""
        pix = vol[k][::-1, ::-1] if flipped else vol[k]
        stored = np.round(pix + 1024).astype(np.int16)
        ds.PixelData = stored.tobytes()
        ds.save_as(out_dir / f"CT_{k + 1:04d}.dcm", enforce_file_format=True)
    return sop_uids


def _mask_to_nifti(mask: np.ndarray, geom: ScanGeometry, path: Path):
    """Save mask in scanner frame with SimpleITK geometry (index 0 = most inferior slice)."""
    img = sitk.GetImageFromArray(mask[::-1].astype(np.uint8))
    pos = geom.slice_positions_scanner()
    img.SetOrigin(tuple(float(v) for v in pos[-1]))
    img.SetSpacing((geom.pixel_mm, geom.pixel_mm, geom.slice_mm))
    sitk.WriteImage(img, str(path), useCompression=True)


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------
def _report_text(case: str, image_number: int, patient: dict, study_date: str) -> dict:
    if case == "lung":
        exam = "CT CHEST WITH IV CONTRAST"
        history = "64-year-old with cough, hemoptysis and 40 pack-year smoking history."
        findings = [
            ("Lungs", "There is a 3.2 x 2.8 x 3.0 cm lobulated, spiculated soft tissue mass in the right "
                      f"lower lobe, posterior basal segment (series 2, image {image_number}). The mass abuts "
                      "but does not invade the posterior pleura. "
                      "Incidental 7 mm solid nodule in the left upper lobe, likely benign granuloma; "
                      "follow-up per Fleischner guidelines."),
            ("Mediastinum", "No pathologically enlarged mediastinal or hilar lymph nodes. Heart size normal."),
            ("Upper abdomen", "Liver, spleen and adrenal glands unremarkable."),
            ("Bones", "No suspicious osseous lesion."),
        ]
        impression = ("1. 3.2 cm spiculated right lower lobe mass, highly suspicious for primary "
                      "bronchogenic carcinoma. Recommend tissue sampling and PET-CT staging.\n"
                      "2. 7 mm left upper lobe nodule, likely benign.")
    else:
        exam = "CT ABDOMEN WITH IV CONTRAST (PORTAL VENOUS PHASE)"
        history = "58-year-old with chronic hepatitis B, rising AFP."
        findings = [
            ("Liver", "Normal liver size. There is a 4.4 x 3.8 x 4.0 cm hypoattenuating, heterogeneously "
                      "enhancing mass in hepatic segment 7 of the right lobe (series 2, image "
                      f"{image_number}). A 1.2 cm simple cyst is noted in segment 3, benign. "
                      "No biliary dilatation."),
            ("Spleen", "Normal."),
            ("Lung bases", "Clear."),
            ("Bones", "No suspicious osseous lesion."),
        ]
        impression = ("1. 4.4 cm segment 7 hepatic mass, suspicious for hepatocellular carcinoma "
                      "(LI-RADS 5 features not fully assessable on single phase). Multidisciplinary "
                      "tumour board review recommended.\n2. Segment 3 simple cyst, benign.")
    return {"exam": exam, "history": history, "findings": findings, "impression": impression}


def write_report_pdf(path: Path, rep: dict, patient: dict, study_date: str):
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=letter, title="Radiology Report")
    d = _dt.datetime.strptime(study_date, "%Y%m%d").strftime("%m/%d/%Y")
    story = [
        Paragraph("Riverside General Hospital - Department of Radiology", styles["Title"]),
        Paragraph(f"Patient Name: {patient['display_name']}", styles["Normal"]),
        Paragraph(f"MRN: {patient['id']} &nbsp;&nbsp; DOB: {patient['dob_display']} &nbsp;&nbsp; "
                  f"Accession: {patient['accession']}", styles["Normal"]),
        Paragraph(f"Exam: {rep['exam']} &nbsp;&nbsp; Exam date: {d}", styles["Normal"]),
        Spacer(1, 10),
        Paragraph("<b>CLINICAL HISTORY:</b> " + rep["history"], styles["Normal"]),
        Paragraph("<b>TECHNIQUE:</b> Axial images acquired after IV contrast; 2.5 mm reconstructions.",
                  styles["Normal"]),
        Paragraph("<b>COMPARISON:</b> None.", styles["Normal"]),
        Spacer(1, 6),
        Paragraph("<b>FINDINGS:</b>", styles["Normal"]),
    ]
    for head, txt in rep["findings"]:
        story.append(Paragraph(f"<b>{head}:</b> {txt}", styles["Normal"]))
    story += [Spacer(1, 6), Paragraph("<b>IMPRESSION:</b>", styles["Normal"])]
    for line in rep["impression"].split("\n"):
        story.append(Paragraph(line, styles["Normal"]))
    story += [Spacer(1, 10), Paragraph("Electronically signed by: Dr. A. Radiologist, MD", styles["Normal"])]
    doc.build(story)


# --------------------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------------------
def make_phantom(out_dir: str | Path, case: str = "lung", seed: int = 7, *, flip_diag: bool = False) -> dict:
    if case not in CASES:
        raise ValueError(f"unknown case {case!r}; choose from {sorted(CASES)}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    patient = {"name": "PHANTOM^DAMU", "display_name": "Damu Phantom", "id": "DAMU-0001",
               "dob": "19620314", "dob_display": "03/14/1962", "sex": "O", "accession": "ACC778812"}

    # Diagnostic scanner: body frame sits 600 mm into the gantry, no rotation.
    diag = ScanGeometry(rows=256, cols=256, pixel_mm=1.4, slice_mm=2.5, z_top_body=135.0,
                        n_slices=113, R=np.eye(3), t=np.array([0.0, 0.0, -600.0]))
    # Planning CT: patient set up on the RT couch - different pose, FOV, spacing.
    plan = ScanGeometry(rows=320, cols=320, pixel_mm=1.25, slice_mm=3.0, z_top_body=140.0,
                        n_slices=98, R=rotation_matrix(2.0, -1.5, 4.0), t=np.array([12.0, -18.0, -365.0]))

    diag_vol, diag_gt = synthesize(diag, case, contrast=True, noise_sd=10.0, seed=seed)
    plan_vol, plan_gt = synthesize(plan, case, contrast=False, noise_sd=15.0, seed=seed + 1)

    write_ct_series(diag_vol, diag, out / "diag_ct", patient=patient,
                    study_uid=generate_uid(prefix=DAMU_UID_ROOT), for_uid=generate_uid(prefix=DAMU_UID_ROOT),
                    series_number=2, description="AXIAL 2.5mm C+", study_desc="CT DIAGNOSTIC",
                    contrast=True, manufacturer="DamuPhantom DiagScanner", study_date="20261102",
                    flipped=flip_diag)
    write_ct_series(plan_vol, plan, out / "planning_ct", patient=patient,
                    study_uid=generate_uid(prefix=DAMU_UID_ROOT), for_uid=generate_uid(prefix=DAMU_UID_ROOT),
                    series_number=1, description="RT PLANNING 3mm", study_desc="CT SIMULATION",
                    contrast=False, manufacturer="DamuPhantom SimCT", study_date="20261120")

    # Image number of the slice through the target centre (instance 1 = most superior).
    target = next(les for les in CASES[case] if les.is_target)
    image_number = int(round((diag.z_top_body - target.center[2]) / diag.slice_mm)) + 1
    rep = _report_text(case, image_number, patient, "20261102")
    write_report_pdf(out / "report.pdf", rep, patient, "20261102")

    gtd = out / "ground_truth"
    gtd.mkdir(exist_ok=True)
    _mask_to_nifti(diag_gt, diag, gtd / "gtv_diag.nii.gz")
    _mask_to_nifti(plan_gt, plan, gtd / "gtv_planning.nii.gz")
    truth = {
        "case": case,
        "target": {"name": target.name, "center_body_mm": target.center,
                   "diameters_mm": [2 * r for r in target.radii]},
        "target_center_diag_mm": (diag.R @ np.array(target.center) + diag.t).tolist(),
        "target_center_planning_mm": (plan.R @ np.array(target.center) + plan.t).tolist(),
        "referenced_image_number": image_number,
        "diag_to_planning": {"R": (plan.R @ diag.R.T).tolist(),
                             "t": (plan.t - plan.R @ diag.R.T @ diag.t).tolist()},
        "gt_voxels_planning": int(plan_gt.sum()),
        "gt_volume_cc_planning": float(plan_gt.sum() * plan.pixel_mm**2 * plan.slice_mm / 1000),
    }
    (gtd / "truth.json").write_text(json.dumps(truth, indent=2))
    return truth
