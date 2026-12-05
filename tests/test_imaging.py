import numpy as np
import pydicom
import pytest

from damu.imaging.anatomy import compute_anatomy
from damu.imaging.registration import register, transfer_mask
from damu.imaging.segmentation import refine_on_planning, segment_lesion
from damu.io.dicom_io import DicomError, load_ct_series
from damu.io.rtstruct import RoiSpec, read_rtstruct_masks, write_rtstruct
from damu.qa.evaluate import compare, reference_on_grid


@pytest.fixture(scope="module")
def lung(phantoms):
    p = phantoms["lung"]
    diag, plan = load_ct_series(p / "diag_ct"), load_ct_series(p / "planning_ct")
    return {"diag": diag, "plan": plan,
            "gt_diag": reference_on_grid(diag, p / "ground_truth/gtv_diag.nii.gz"),
            "gt_plan": reference_on_grid(plan, p / "ground_truth/gtv_planning.nii.gz")}


def test_series_geometry(lung, truth):
    d = lung["diag"]
    assert d.array.shape == (113, 256, 256)
    assert d.spacing == pytest.approx((1.4, 1.4, 2.5))
    # array index increases superiorly; instance numbers run superior->inferior
    assert d.slices[0].instance_number == 113 and d.slices[-1].instance_number == 1
    k = d.index_of_instance(truth["lung"]["referenced_image_number"])
    assert d.index(truth["lung"]["target_center_diag_mm"])[0] == pytest.approx(k, abs=0.5)
    assert -1100 < d.array.min() and d.array.max() < 3100


def test_loader_rejects_missing(tmp_path):
    with pytest.raises(DicomError):
        load_ct_series(tmp_path)


def test_registration_recovers_setup_transform(lung, truth):
    plan, diag = lung["plan"], lung["diag"]
    reg = register(plan, diag, compute_anatomy(plan).body)
    p = np.array(reg.transform.TransformPoint(tuple(truth["lung"]["target_center_planning_mm"])))
    assert np.linalg.norm(p - truth["lung"]["target_center_diag_mm"]) < 1.0  # target registration error, mm
    assert reg.ncc_body > 0.7


def test_segmentation_and_transfer(lung, truth):
    diag, plan = lung["diag"], lung["plan"]
    seg = segment_lesion(diag, truth["lung"]["target_center_diag_mm"], [30, 30, 30])
    assert seg.ok and compare(seg.mask, lung["gt_diag"], diag.spacing)["dice"] > 0.93
    reg = register(plan, diag, compute_anatomy(plan).body)
    prior = transfer_mask(seg.mask, diag, plan, reg)
    ref = refine_on_planning(plan, prior)
    assert ref.ok
    assert compare(ref.mask, lung["gt_plan"], plan.spacing)["dice"] > 0.93


def test_rtstruct_roundtrip_and_independent_reader(lung, tmp_path):
    plan = lung["plan"]
    path = write_rtstruct(plan, [RoiSpec("DRAFT_GTV1", lung["gt_plan"])], tmp_path / "rs.dcm")
    back = read_rtstruct_masks(path, plan)["DRAFT_GTV1"]
    assert compare(back, lung["gt_plan"], plan.spacing)["dice"] > 0.995

    ds = pydicom.dcmread(path)
    assert ds.Modality == "RTSTRUCT" and ds.ApprovalStatus == "UNAPPROVED"
    assert ds.StudyInstanceUID == plan.study_uid and ds.PatientID == plan.header.PatientID
    assert ds.ReferencedFrameOfReferenceSequence[0].FrameOfReferenceUID == plan.frame_of_reference_uid
    sops = {s.sop_instance_uid for s in plan.slices}
    for c in ds.ROIContourSequence[0].ContourSequence:
        assert c.ContourImageSequence[0].ReferencedSOPInstanceUID in sops
        assert c.ContourGeometricType == "CLOSED_PLANAR" and int(c.NumberOfContourPoints) >= 3

    rt_utils = pytest.importorskip("rt_utils")
    b = rt_utils.RTStructBuilder.create_from(dicom_series_path=str(plan.source_dir), rt_struct_path=str(path))
    m = b.get_roi_mask_by_name("DRAFT_GTV1")
    k_of = {s.sop_instance_uid: k for k, s in enumerate(plan.slices)}
    ours = np.stack([back[k_of[str(d.SOPInstanceUID)]] for d in b.series_data], axis=-1)
    assert 2 * (m & ours).sum() / (m.sum() + ours.sum()) > 0.995
