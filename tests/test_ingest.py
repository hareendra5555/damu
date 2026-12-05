import shutil
import stat
import zipfile

import numpy as np
import pydicom
import pytest
from pydicom.uid import JPEG2000Lossless, RLELossless, generate_uid

from damu.io.archive import ArchiveError, ingest_upload, safe_extract_zip
from damu.io.dicom_io import DicomError, load_ct_series, select_series


@pytest.fixture()
def messy_folder(phantoms, tmp_path):
    """Planning CT plus a scout image, a short second recon series, a multi-frame object and junk."""
    src = phantoms["lung"] / "planning_ct"
    d = tmp_path / "messy"
    shutil.copytree(src, d / "main")
    files = sorted((d / "main").iterdir())
    scout = pydicom.dcmread(files[0])
    scout.SeriesInstanceUID, scout.SOPInstanceUID = generate_uid(), generate_uid()
    scout.ImageType = ["ORIGINAL", "PRIMARY", "LOCALIZER"]
    scout.save_as(d / "scout.dcm")
    short_uid = generate_uid()
    (d / "recon2").mkdir()
    for i, f in enumerate(files[:20]):
        ds = pydicom.dcmread(f)
        ds.SeriesInstanceUID, ds.SOPInstanceUID = short_uid, generate_uid()
        ds.SeriesDescription = "LUNG KERNEL"
        ds.save_as(d / "recon2" / f"r{i}.dcm")
    mf = pydicom.dcmread(files[1])
    mf.SeriesInstanceUID, mf.SOPInstanceUID, mf.NumberOfFrames = generate_uid(), generate_uid(), 2
    mf.save_as(d / "multiframe.dcm")
    (d / "notes.txt").write_text("not dicom")
    shutil.copy(files[2], d / "duplicate_of_slice3.dcm")  # same SOP instance twice
    return d


def test_series_selection_skips_scouts_and_picks_main_series(messy_folder, phantoms):
    files, notes = select_series(messy_folder)
    assert len(files) == 98
    joined = " | ".join(notes)
    assert "localiser" in joined and "multi-frame" in joined and "using #1" in joined
    ct = load_ct_series(messy_folder)
    ref = load_ct_series(phantoms["lung"] / "planning_ct")
    assert np.array_equal(ct.array, ref.array)


@pytest.mark.parametrize("syntax", [RLELossless, JPEG2000Lossless], ids=["rle", "jpeg2000"])
def test_compressed_transfer_syntax(phantoms, tmp_path, syntax):
    src = phantoms["lung"] / "planning_ct"
    out = tmp_path / "compressed"
    out.mkdir()
    for f in sorted(src.iterdir())[:12]:
        ds = pydicom.dcmread(f)
        ds.compress(syntax)
        ds.save_as(out / f.name)
    assert pydicom.dcmread(next(out.iterdir())).file_meta.TransferSyntaxUID == syntax
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    for f in sorted(src.iterdir())[:12]:
        shutil.copy(f, ref_dir / f.name)
    assert np.array_equal(load_ct_series(out).array, load_ct_series(ref_dir).array)


def test_non_axial_rejected(phantoms, tmp_path):
    out = tmp_path / "sag"
    shutil.copytree(phantoms["lung"] / "planning_ct", out)
    for f in out.iterdir():
        ds = pydicom.dcmread(f)
        ds.ImageOrientationPatient = [0, 1, 0, 0, 0, -1]
        ds.save_as(f)
    with pytest.raises(DicomError, match="no axial CT series"):
        load_ct_series(out)


def test_missing_folder_and_empty(tmp_path):
    with pytest.raises(DicomError, match="does not exist"):
        load_ct_series(tmp_path / "nope")
    with pytest.raises(DicomError, match="no usable CT"):
        load_ct_series(tmp_path)


def _zip(path, entries):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in entries:
            if isinstance(data, zipfile.ZipInfo):
                z.writestr(data, name)
            else:
                z.writestr(name, data)
    return path


def test_zip_roundtrip(phantoms, tmp_path):
    src = phantoms["lung"] / "planning_ct"
    zp = tmp_path / "ct.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for f in src.iterdir():
            z.write(f, f"PATIENT/STUDY/{f.name}")
        z.writestr("__MACOSX/._junk", b"x")
    folder = ingest_upload(zp, tmp_path / "x")
    assert load_ct_series(folder).array.shape == (98, 320, 320)


@pytest.mark.parametrize("name", ["../evil.dcm", "/abs/evil.dcm", "a/../../evil.dcm", "C:/evil.dcm"])
def test_zip_slip_rejected(tmp_path, name):
    zp = _zip(tmp_path / "e.zip", [(name, b"x")])
    with pytest.raises(ArchiveError, match="unsafe path"):
        safe_extract_zip(zp, tmp_path / "out")
    assert not (tmp_path / "evil.dcm").exists()


def test_zip_symlink_rejected(tmp_path):
    info = zipfile.ZipInfo("link")
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    zp = tmp_path / "l.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr(info, "/etc/passwd")
    with pytest.raises(ArchiveError, match="symbolic link"):
        safe_extract_zip(zp, tmp_path / "out")


def test_zip_bomb_and_limits(tmp_path):
    zp = _zip(tmp_path / "b.zip", [("zeros.bin", b"\0" * (80 * 1024**2))])
    with pytest.raises(ArchiveError, match="zip bomb"):
        safe_extract_zip(zp, tmp_path / "o1")
    with pytest.raises(ArchiveError, match="expands beyond"):
        safe_extract_zip(zp, tmp_path / "o2", max_total_bytes=10 * 1024**2)
    many = _zip(tmp_path / "m.zip", [(f"f{i}", b"x") for i in range(30)])
    with pytest.raises(ArchiveError, match="limit 10"):
        safe_extract_zip(many, tmp_path / "o3", max_files=10)
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"PK\x03\x04garbage")
    with pytest.raises(ArchiveError):
        safe_extract_zip(bad, tmp_path / "o4")
