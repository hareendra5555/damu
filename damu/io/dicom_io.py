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
    notes: list[str] = field(default_factory=list)  # series-selection notes for the QA report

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


MAX_SLICES = 2500
MAX_VOXELS = 700_000_000  # ~2.8 GB as float32; protects the service from pathological inputs


def _iter_headers(path: Path):
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    for f in files:
        if f.name.startswith(".") or f.name.upper() == "DICOMDIR":
            continue
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
        except Exception as e:  # not DICOM / truncated: skipped, but traceable
            log.debug("skipping non-DICOM file %s: %s", f.name, e)
            continue
        yield f, ds


def _is_axial(ds) -> bool:
    try:
        iop = [float(v) for v in ds.ImageOrientationPatient]
    except Exception:
        return False
    return abs(iop[0]) >= 0.7 and abs(iop[4]) >= 0.7


def select_series(path: str | Path, series_uid: str | None = None) -> tuple[list[Path], list[str]]:
    """Choose the CT image series to use and explain the choice.

    Excludes localisers/scouts, non-image objects, multi-frame (Enhanced CT) instances and duplicate SOP
    instances. Prefers the axial series with most slices, then the thinnest slices.
    """
    path = Path(path)
    if not path.exists():
        raise DicomError(f"{path} does not exist")
    groups: dict[str, dict[str, tuple[Path, pydicom.Dataset]]] = defaultdict(dict)
    skipped: dict[str, int] = defaultdict(int)
    for f, ds in _iter_headers(path):
        is_ct = str(getattr(ds, "SOPClassUID", "")) in CT_SOP_CLASSES or getattr(ds, "Modality", "") == "CT"
        if not is_ct:
            skipped["non-CT objects"] += 1
            continue
        if "LOCALIZER" in [str(t).upper() for t in getattr(ds, "ImageType", [])]:
            skipped["localiser/scout images"] += 1
            continue
        if int(getattr(ds, "NumberOfFrames", 1) or 1) > 1:
            skipped["multi-frame (Enhanced CT) instances - convert to single-frame"] += 1
            continue
        if "SeriesInstanceUID" not in ds or "SOPInstanceUID" not in ds:
            skipped["instances missing UIDs"] += 1
            continue
        groups[str(ds.SeriesInstanceUID)].setdefault(str(ds.SOPInstanceUID), (f, ds))
    notes = [f"skipped {n} {why}" for why, n in skipped.items()]
    if not groups:
        raise DicomError(f"no usable CT image series under {path}" + (f" ({'; '.join(notes)})" if notes else ""))

    def info(uid):
        items = list(groups[uid].values())
        ds0 = items[0][1]
        return {"uid": uid, "n": len(items), "axial": all(_is_axial(d) for _, d in items),
                "thickness": float(getattr(ds0, "SliceThickness", 0) or 0) or 99.0,
                "desc": str(getattr(ds0, "SeriesDescription", "")), "number": getattr(ds0, "SeriesNumber", None)}

    infos = [info(u) for u in groups]
    if series_uid is not None:
        if series_uid not in groups:
            raise DicomError(f"series {series_uid} not found under {path}")
        chosen = next(i for i in infos if i["uid"] == series_uid)
    else:
        usable = [i for i in infos if i["axial"] and i["n"] >= 3]
        if not usable:
            raise DicomError("no axial CT series with at least 3 slices under "
                             f"{path}: " + "; ".join(f"#{i['number']} '{i['desc']}' ({i['n']} slices, "
                                                      f"{'axial' if i['axial'] else 'non-axial'})" for i in infos))
        chosen = sorted(usable, key=lambda i: (-i["n"], i["thickness"]))[0]
    if len(infos) > 1:
        notes.append(f"{len(infos)} CT series found; using #{chosen['number']} '{chosen['desc']}' "
                     f"({chosen['n']} slices)")
    files = [f for f, _ in groups[chosen["uid"]].values()]
    return files, notes


def load_ct_series(path: str | Path, series_uid: str | None = None) -> CTSeries:
    path = Path(path)
    files, notes = select_series(path, series_uid)
    for n in notes:
        log.info("%s: %s", path.name, n)
    if len(files) > MAX_SLICES:
        raise DicomError(f"series has {len(files)} slices (limit {MAX_SLICES})")
    dss = []
    for f in files:
        try:
            dss.append(pydicom.dcmread(f))
        except Exception as e:
            raise DicomError(f"cannot read {f.name}: {e}") from e
    if len(dss) < 3:
        raise DicomError("CT series has fewer than 3 slices")
    for d in dss:
        for kw in ("ImageOrientationPatient", "ImagePositionPatient", "PixelSpacing", "Rows", "Columns"):
            if kw not in d:
                raise DicomError(f"{Path(str(d.filename)).name}: missing required attribute {kw}")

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
    if len(dss) * rows * cols > MAX_VOXELS:
        raise DicomError(f"volume too large ({len(dss)}x{rows}x{cols} voxels)")
    ps = [float(v) for v in dss[0].PixelSpacing]  # [row spacing (dy), column spacing (dx)]
    if min(ps) <= 0:
        raise DicomError(f"invalid PixelSpacing {ps}")
    vol = np.empty((len(dss), rows, cols), np.float32)
    for k, d in enumerate(dss):
        if int(d.Rows) != rows or int(d.Columns) != cols:
            raise DicomError("slice matrix size changes within series")
        if not np.allclose([float(v) for v in d.PixelSpacing], ps, atol=1e-4):
            raise DicomError("pixel spacing changes within series")
        try:
            pix = d.pixel_array
        except Exception as e:  # compressed syntax without a decoder, corrupt data, ...
            ts = getattr(getattr(d, "file_meta", None), "TransferSyntaxUID", None)
            raise DicomError(f"cannot decode pixel data of {Path(str(d.filename)).name} "
                             f"(transfer syntax {getattr(ts, 'name', ts)}): {e}") from e
        if pix.ndim != 2:
            raise DicomError("only single-frame greyscale CT slices are supported")
        slope = float(getattr(d, "RescaleSlope", 1.0) or 1.0)
        inter = float(getattr(d, "RescaleIntercept", 0.0) or 0.0)
        vol[k] = pix.astype(np.float32) * slope + inter

    img = sitk.GetImageFromArray(vol)
    del vol  # keep ONE copy of the volume: the array below is a read-only view of the image's own buffer
    img.SetSpacing((ps[1], ps[0], dz))
    img.SetOrigin(tuple(pos[0]))
    img.SetDirection(tuple(np.stack([row_dir, col_dir, normal], axis=1).ravel()))

    slices = [
        SliceRef(str(d.SOPInstanceUID), str(d.SOPClassUID),
                 int(d.InstanceNumber) if getattr(d, "InstanceNumber", None) is not None else None,
                 (float(d.ImagePositionPatient[0]), float(d.ImagePositionPatient[1]), float(d.ImagePositionPatient[2])))
        for d in dss
    ]
    header = pydicom.dcmread(Path(str(dss[0].filename)), stop_before_pixels=True)
    if "FrameOfReferenceUID" not in header:
        raise DicomError("CT series lacks FrameOfReferenceUID")
    return CTSeries(image=img, array=sitk.GetArrayViewFromImage(img), slices=slices, header=header, source_dir=path, iop=tuple(iop),
                    notes=notes)
