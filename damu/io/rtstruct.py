"""DICOM RT Structure Set writer/reader bound to a planning CT series."""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import UID, ExplicitVRLittleEndian, generate_uid
from scipy import ndimage
from skimage import draw, measure

from damu import __version__
from damu.io.dicom_io import CTSeries

RTSTRUCT_SOP_CLASS = UID("1.2.840.10008.5.1.4.1.1.481.3")
UID_PREFIX = "1.2.826.0.1.3680043.10.1561."


@dataclass
class RoiSpec:
    name: str
    mask: np.ndarray  # bool (k,row,col) on the CT grid
    color: tuple[int, int, int] = (255, 0, 0)
    interpreted_type: str = "GTV"
    description: str = ""


def _slice_contours(mask2d: np.ndarray, tolerance: float = 0.25) -> list[np.ndarray]:
    """Closed outer contours of each connected region (holes filled) in (row, col) pixel units."""
    filled = ndimage.binary_fill_holes(mask2d)
    out = []
    for c in measure.find_contours(np.pad(filled, 1).astype(np.float32), 0.5):
        c = c - 1.0
        if len(c) > 4:
            c = measure.approximate_polygon(c, tolerance)
        if np.allclose(c[0], c[-1]):
            c = c[:-1]
        if len(c) >= 3:
            out.append(c)
    return out


def _to_patient(ct: CTSeries, k: int, contour_rc: np.ndarray) -> np.ndarray:
    ipp = np.array(ct.slices[k].ipp)
    iop = np.array(ct.iop)
    dx, dy = ct.spacing[0], ct.spacing[1]  # column spacing, row spacing
    rows, cols = contour_rc[:, 0], contour_rc[:, 1]
    return ipp + np.outer(cols * dx, iop[:3]) + np.outer(rows * dy, iop[3:])


def write_rtstruct(ct: CTSeries, rois: list[RoiSpec], out_path: str | Path, *,
                   label: str = "DAMU_DRAFT", series_description: str = "Damu DRAFT GTV - NOT APPROVED",
                   algorithm_name: str = "Damu") -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    now = _dt.datetime.now()
    sop_uid = generate_uid(prefix=UID_PREFIX)

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = RTSTRUCT_SOP_CLASS
    meta.MediaStorageSOPInstanceUID = sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = UID(UID_PREFIX + "1")
    ds = FileDataset(str(out_path), {}, file_meta=meta, preamble=b"\0" * 128)
    h = ct.header

    # Patient / study (copied so the TPS associates it with the planning CT)
    for kw in ("PatientName", "PatientID", "PatientBirthDate", "PatientSex", "StudyInstanceUID",
               "StudyDate", "StudyTime", "StudyID", "AccessionNumber", "ReferringPhysicianName",
               "StudyDescription"):
        setattr(ds, kw, getattr(h, kw, ""))
    # RT series / equipment / SOP common
    ds.Modality = "RTSTRUCT"
    ds.SeriesInstanceUID = generate_uid(prefix=UID_PREFIX)
    ds.SeriesNumber = 9001
    ds.SeriesDescription = series_description
    ds.Manufacturer = "Damu research prototype"
    ds.ManufacturerModelName = "Damu"
    ds.SoftwareVersions = __version__
    ds.OperatorsName = ""
    ds.SOPClassUID = RTSTRUCT_SOP_CLASS
    ds.SOPInstanceUID = sop_uid
    ds.InstanceCreationDate = now.strftime("%Y%m%d")
    ds.InstanceCreationTime = now.strftime("%H%M%S")
    ds.SpecificCharacterSet = "ISO_IR 100"
    # Structure set module
    ds.StructureSetLabel = label[:16]
    ds.StructureSetName = label[:64]
    ds.StructureSetDescription = "Automatically generated DRAFT. Requires physician review and approval."
    ds.StructureSetDate = now.strftime("%Y%m%d")
    ds.StructureSetTime = now.strftime("%H%M%S")
    ds.InstanceNumber = 1

    contour_images = Sequence()
    for s in ct.slices:
        ci = Dataset()
        ci.ReferencedSOPClassUID = s.sop_class_uid
        ci.ReferencedSOPInstanceUID = s.sop_instance_uid
        contour_images.append(ci)
    rt_series = Dataset()
    rt_series.SeriesInstanceUID = ct.series_uid
    rt_series.ContourImageSequence = contour_images
    rt_study = Dataset()
    rt_study.ReferencedSOPClassUID = "1.2.840.10008.3.1.2.3.1"  # Detached Study Management (retired, conventional)
    rt_study.ReferencedSOPInstanceUID = ct.study_uid
    rt_study.RTReferencedSeriesSequence = Sequence([rt_series])
    ref_for = Dataset()
    ref_for.FrameOfReferenceUID = ct.frame_of_reference_uid
    ref_for.RTReferencedStudySequence = Sequence([rt_study])
    ds.ReferencedFrameOfReferenceSequence = Sequence([ref_for])
    ds.FrameOfReferenceUID = ct.frame_of_reference_uid

    ss_rois, roi_contours, observations = Sequence(), Sequence(), Sequence()
    for n, roi in enumerate(rois, start=1):
        if roi.mask.shape != ct.array.shape:
            raise ValueError(f"ROI {roi.name}: mask shape {roi.mask.shape} != CT {ct.array.shape}")
        item = Dataset()
        item.ROINumber = n
        item.ReferencedFrameOfReferenceUID = ct.frame_of_reference_uid
        item.ROIName = roi.name[:64]
        item.ROIDescription = roi.description[:64]
        item.ROIGenerationAlgorithm = "AUTOMATIC"
        item.ROIGenerationDescription = f"{algorithm_name} {__version__} draft"[:64]
        ss_rois.append(item)

        contours = Sequence()
        for k in np.nonzero(roi.mask.any(axis=(1, 2)))[0]:
            for c in _slice_contours(roi.mask[k]):
                pts = _to_patient(ct, int(k), c)
                cd = Dataset()
                img_ref = Dataset()
                img_ref.ReferencedSOPClassUID = ct.slices[k].sop_class_uid
                img_ref.ReferencedSOPInstanceUID = ct.slices[k].sop_instance_uid
                cd.ContourImageSequence = Sequence([img_ref])
                cd.ContourGeometricType = "CLOSED_PLANAR"
                cd.NumberOfContourPoints = len(pts)
                cd.ContourData = [round(float(v), 3) for v in pts.ravel()]
                contours.append(cd)
        rc = Dataset()
        rc.ROIDisplayColor = list(roi.color)
        rc.ReferencedROINumber = n
        rc.ContourSequence = contours
        roi_contours.append(rc)

        obs = Dataset()
        obs.ObservationNumber = n
        obs.ReferencedROINumber = n
        obs.ROIObservationLabel = roi.name[:16]
        obs.RTROIInterpretedType = roi.interpreted_type
        obs.ROIInterpreter = ""
        observations.append(obs)

    ds.StructureSetROISequence = ss_rois
    ds.ROIContourSequence = roi_contours
    ds.RTROIObservationsSequence = observations
    ds.ApprovalStatus = "UNAPPROVED"  # Approval module (U) of the RT Structure Set IOD
    ds.save_as(out_path, enforce_file_format=True)
    return out_path


def read_rtstruct_masks(rtstruct_path: str | Path, ct: CTSeries) -> dict[str, np.ndarray]:
    """Rasterise every ROI in an RTSTRUCT onto the given CT grid (even-odd fill per slice)."""
    ds = pydicom.dcmread(rtstruct_path)
    names = {int(r.ROINumber): str(r.ROIName) for r in ds.StructureSetROISequence}
    sop_to_k = {s.sop_instance_uid: k for k, s in enumerate(ct.slices)}
    out: dict[str, np.ndarray] = {}
    for rc in ds.ROIContourSequence:
        mask = np.zeros(ct.array.shape, bool)
        for c in getattr(rc, "ContourSequence", []):
            pts = np.array(c.ContourData, float).reshape(-1, 3)
            if hasattr(c, "ContourImageSequence") and c.ContourImageSequence[0].ReferencedSOPInstanceUID in sop_to_k:
                k = sop_to_k[c.ContourImageSequence[0].ReferencedSOPInstanceUID]
            else:
                k = int(round(ct.index(pts[0])[0]))
            idx = np.array([ct.index(p) for p in pts])
            rr, cc = draw.polygon(idx[:, 1], idx[:, 2], shape=mask.shape[1:])
            sl = np.zeros(mask.shape[1:], bool)
            sl[rr, cc] = True
            mask[k] ^= sl
        out[names[int(rc.ReferencedROINumber)]] = mask
    return out
