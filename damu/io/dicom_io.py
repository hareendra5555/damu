"""DICOM CT series loading with full slice bookkeeping (needed to reference SOP instances in RTSTRUCT)."""
from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

log = logging.getLogger(__name__)

CT_SOP_CLASSES = {"1.2.840.10008.5.1.4.1.1.2", "1.2.840.10008.5.1.4.1.1.2.1"}  # CT, Enhanced CT


class DicomError(RuntimeError):
    pass


@dataclass
class SliceRef:
    sop_instance_uid: str
    sop_class_uid: str
    instance_number: int | None
    ipp: tuple[float, float, float]


@dataclass
class CTSeries:
    """A CT volume in HU.

    ``array`` is indexed (k, row, col) with k ordered by increasing position along the slice
    normal, which is the same ordering as the SimpleITK ``image`` z index.
    """

    image: sitk.Image
    array: np.ndarray
    slices: list[SliceRef]
    header: pydicom.Dataset  # first slice header (no pixel data) for patient/study attributes
    source_dir: Path
    iop: tuple[float, ...] = field(default=(1, 0, 0, 0, 1, 0))

    @property
    def spacing(self) -> tuple[float, float, float]:
        return tuple(self.image.GetSpacing())  # (x, y, z)

    @property
    def frame_of_reference_uid(self) -> str:
        return str(self.header.FrameOfReferenceUID)

    @property
    def study_uid(self) -> str:
        return str(self.header.StudyInstanceUID)

    @property
    def series_uid(self) -> str:
        return str(self.header.SeriesInstanceUID)

    @property
    def display_flips(self) -> tuple[bool, bool]:
        """(flip left-right, flip up-down) that bring stored pixels to radiological display convention:
        image left = patient right (+x columns), image top = anterior (+y rows)."""
        return bool(self.iop[0] < 0), bool(self.iop[4] < 0)

    def index_of_instance(self, instance_number: int) -> int | None:
        for k, s in enumerate(self.slices):
            if s.instance_number == instance_number:
                return k
        return None

    def physical(self, k: float, row: float, col: float) -> np.ndarray:
        return np.array(self.image.TransformContinuousIndexToPhysicalPoint((float(col), float(row), float(k))))

    def index(self, point_mm) -> np.ndarray:
        """Continuous (k, row, col) index of a physical point."""
        c, r, k = self.image.TransformPhysicalPointToContinuousIndex(tuple(float(v) for v in point_mm))
        return np.array([k, r, c])

    def mask_image(self, mask: np.ndarray) -> sitk.Image:
        img = sitk.GetImageFromArray(mask.astype(np.uint8))
        img.CopyInformation(self.image)
        return img


def _iter_dicom_files(path: Path):
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    for f in files:
        try:
            ds = pydicom.dcmread(f, force=False)
        except Exception:  # not DICOM
            continue
        yield f, ds


def load_ct_series(path: str | Path, series_uid: str | None = None) -> CTSeries:
    path = Path(path)
    if not path.exists():
        raise DicomError(f"{path} does not exist")
    groups: dict[str, list[pydicom.Dataset]] = defaultdict(list)
    for _, ds in _iter_dicom_files(path):
        if str(getattr(ds, "SOPClassUID", "")) in CT_SOP_CLASSES or getattr(ds, "Modality", "") == "CT":
            if "PixelData" in ds:
                groups[str(ds.SeriesInstanceUID)].append(ds)
    if not groups:
        raise DicomError(f"no CT image instances found under {path}")
    if series_uid is None:
        if len(groups) > 1:
            log.warning("%d CT series under %s; using the one with most slices", len(groups), path)
        series_uid = max(groups, key=lambda k: len(groups[k]))
    elif series_uid not in groups:
        raise DicomError(f"series {series_uid} not found under {path}")
    dss = groups[series_uid]
    if len(dss) < 3:
        raise DicomError("CT series has fewer than 3 slices")

    iop = np.array([float(v) for v in dss[0].ImageOrientationPatient])
    for ds in dss:
        if not np.allclose([float(v) for v in ds.ImageOrientationPatient], iop, atol=1e-4):
            raise DicomError("inconsistent ImageOrientationPatient within series (gantry tilt / mixed)")
    row_dir, col_dir = iop[:3], iop[3:]
    if abs(row_dir[0]) < 0.7 or abs(col_dir[1]) < 0.7:
        raise DicomError("only axial CT series are supported (ImageOrientationPatient "
                         f"{[round(float(v), 3) for v in iop]} is not axial)")
    normal = np.cross(row_dir, col_dir)
    dss.sort(key=lambda d: float(np.dot(normal, [float(v) for v in d.ImagePositionPatient])))
    pos = np.array([[float(v) for v in d.ImagePositionPatient] for d in dss])
    proj = pos @ normal
    gaps = np.diff(proj)
    if np.any(gaps <= 1e-3):
        raise DicomError("duplicate slice positions in CT series")
    dz = float(np.median(gaps))
    if np.max(np.abs(gaps - dz)) > 0.05 * dz + 0.01:
        raise DicomError(f"non-uniform slice spacing (gaps {gaps.min():.3f}-{gaps.max():.3f} mm); "
                         "resample the series before use")

    rows, cols = int(dss[0].Rows), int(dss[0].Columns)
    ps = [float(v) for v in dss[0].PixelSpacing]  # [row spacing (dy), column spacing (dx)]
    vol = np.empty((len(dss), rows, cols), np.float32)
    for k, d in enumerate(dss):
        if int(d.Rows) != rows or int(d.Columns) != cols:
            raise DicomError("slice matrix size changes within series")
        slope = float(getattr(d, "RescaleSlope", 1.0))
        inter = float(getattr(d, "RescaleIntercept", 0.0))
        vol[k] = d.pixel_array.astype(np.float32) * slope + inter

    img = sitk.GetImageFromArray(vol)
    img.SetSpacing((ps[1], ps[0], dz))
    img.SetOrigin(tuple(pos[0]))
    img.SetDirection(tuple(np.stack([row_dir, col_dir, normal], axis=1).ravel()))

    slices = [
        SliceRef(str(d.SOPInstanceUID), str(d.SOPClassUID),
                 int(d.InstanceNumber) if getattr(d, "InstanceNumber", None) is not None else None,
                 tuple(float(v) for v in d.ImagePositionPatient))
        for d in dss
    ]
    header = pydicom.dcmread(Path(dss[0].filename), stop_before_pixels=True)
    if "FrameOfReferenceUID" not in header:
        raise DicomError("CT series lacks FrameOfReferenceUID")
    return CTSeries(image=img, array=vol, slices=slices, header=header, source_dir=path, iop=tuple(iop))
