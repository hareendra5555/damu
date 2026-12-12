"""Second, independent delineation (local lesion network) and its fusion with the first."""
from types import SimpleNamespace

import numpy as np
import pytest

from damu.imaging import nodule_net
from damu.imaging.segmentation import fuse_with_learned_core
from damu.pipeline import PipelineConfig, PipelineError, run_pipeline
from damu.qa.evaluate import evaluate_rtstruct


def _scene():
    """A 30 mm soft-tissue ball in lung, with a vessel-like bar leaving it."""
    shape = (48, 96, 96)
    kk, rr, cc = np.ogrid[: shape[0], : shape[1], : shape[2]]
    ball = (kk - 24) ** 2 + (rr - 48) ** 2 + (cc - 40) ** 2 <= 15 ** 2
    bar = (abs(kk - 24) <= 2) & (abs(rr - 48) <= 2) & (cc >= 40) & (cc <= 90)
    hu = np.full(shape, -850.0, np.float32)
    hu[ball | bar] = 40.0
    ct = SimpleNamespace(array=hu, spacing=(1.0, 1.0, 1.0))
    core = (kk - 24) ** 2 + (rr - 48) ** 2 + (cc - 40) ** 2 <= 13 ** 2  # the network is conservative
    return ct, ball, bar, core


def _dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum())


def test_fusion_keeps_the_agreed_lesion_and_drops_the_leak():
    ct, ball, bar, core = _scene()
    prior = ball | bar  # intensity rules leaked along the vessel
    res = fuse_with_learned_core(ct, prior, core.astype(np.float32), (0, 0, 0), ct.array.shape)
    assert res.ok and _dice(res.mask, ball) > 0.95 and _dice(res.mask, ball) > _dice(prior, ball)
    assert not res.mask[24, 48, 70:].any()  # vessel far from the core is gone
    assert res.mask[24, 48, 26] and not core[24, 48, 26]  # partial-volume rim next to the core is included
    assert 0 < res.stats["learned_core_cc"] < res.stats["fused_cc"] and res.stats["agreement_dice"] > 0.7


def test_fusion_reports_disagreement_instead_of_choosing():
    ct, ball, bar, core = _scene()
    blind = fuse_with_learned_core(ct, ball, np.zeros(ct.array.shape, np.float32), (0, 0, 0), ct.array.shape)
    assert not blind.ok and blind.mask is ball and "no lesion" in blind.warnings[0]
    sliver = core & (np.indices(core.shape)[2] > 46)
    weak = fuse_with_learned_core(ct, ball, sliver.astype(np.float32), (0, 0, 0), ct.array.shape)
    assert not weak.ok and weak.stats["weak_support"] and (weak.mask == ball).all()  # never shrink to a fragment
    elsewhere = np.zeros(ct.array.shape, np.float32)
    elsewhere[5:10, 5:10, 5:10] = 1.0  # a different lesion in the crop must not be adopted
    other = fuse_with_learned_core(ct, ball, elsewhere, (0, 0, 0), ct.array.shape)
    assert not other.ok and (other.mask == ball).all()


def test_fusion_works_on_a_crop_of_a_larger_scan():
    ct, ball, bar, core = _scene()
    lo, hi = (4, 20, 10), (44, 80, 70)
    crop = core[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
    res = fuse_with_learned_core(ct, ball | bar, crop, lo, hi)
    assert res.ok and res.mask.shape == ct.array.shape and _dice(res.mask, ball) > 0.93


def test_crop_and_tiling_geometry():
    ct = SimpleNamespace(array=np.zeros((200, 512, 512), np.float32), spacing=(0.75, 0.75, 1.25))
    tile_mm = np.array(nodule_net.TILE) * np.array([1.25, 0.742, 0.742])
    lo, hi = nodule_net.crop_bounds(ct, (100, 256, 256), (25, 25, 20), tile_mm)
    size_mm = (hi - lo) * np.array([1.25, 0.75, 0.75])
    assert np.all(size_mm <= tile_mm) and np.all(size_mm > tile_mm - 4)  # one tile of context, not more
    lo, hi = nodule_net.crop_bounds(ct, (2, 5, 500), (25, 25, 20), tile_mm)
    assert np.all(lo >= 0) and np.all(hi <= ct.array.shape)  # clamped at the image edge
    lo, hi = nodule_net.crop_bounds(ct, (100, 256, 256), (80, 80, 40), tile_mm)
    assert (hi - lo)[1] * 0.75 >= 2 * (80 + 20) - 1  # a big lesion gets its margin even if that needs more tiles
    assert nodule_net._starts(100, 128) == [0] and nodule_net._starts(128, 128) == [0]
    starts = nodule_net._starts(250, 128)
    assert starts[0] == 0 and starts[-1] == 122 and all(b - a <= 64 for a, b in zip(starts, starts[1:], strict=False))


def test_memory_check_is_container_aware(monkeypatch):
    pytest.importorskip("psutil")
    monkeypatch.setattr(nodule_net, "_cgroup_limit_bytes", lambda: None)
    host = nodule_net.free_ram_gb()
    assert host > 0
    monkeypatch.setattr(nodule_net, "_cgroup_limit_bytes", lambda: 1 << 30)  # a 1 GB container
    assert nodule_net.free_ram_gb() < 1.0


def test_pipeline_uses_second_method_on_both_scans(phantoms, tmp_path, fake_lesion_model):
    ph = phantoms["lung"]
    qa = run_pipeline(ph / "diag_ct", ph / "report.pdf", ph / "planning_ct", tmp_path, PipelineConfig(mode="offline"))
    t = qa["targets"][0]
    assert qa["status"] == "DRAFT_READY_FOR_PHYSICIAN_REVIEW" and qa["lesion_model"].startswith("lung nodule network")
    assert t["diag_learned_model"]["used"] and t["planning_learned_model"]["used"]
    assert fake_lesion_model["sweeps"] == 1 and fake_lesion_model["calls"] == 3  # find, draw on scan 1, on scan 2
    assert t["learned_finder"]["used"] and t["decision"]["selected_candidate_id"].startswith("N")
    chosen = next(c for c in t["candidates"] if c["candidate_id"] == t["decision"]["selected_candidate_id"])
    assert "3D lesion network" in chosen["labels"] and "also found by the image model" in chosen["labels"]
    assert t["planning_learned_model"]["dice_vs_carried"] > 0.8
    assert t["metrics"]["second_method_agreement"]["diagnostic"] > 0.7
    ev = evaluate_rtstruct(qa["rtstruct"], ph / "planning_ct", ph / "ground_truth/gtv_planning.nii.gz")
    assert ev["dice"] > 0.85 and ev["hd95_mm"] < 4.0


def test_liver_target_does_not_use_the_lung_model(phantoms, tmp_path, fake_lesion_model):
    ph = phantoms["liver"]
    qa = run_pipeline(ph / "diag_ct", ph / "report.pdf", ph / "planning_ct", tmp_path, PipelineConfig(mode="offline"))
    assert fake_lesion_model["calls"] == 0 and qa["targets"][0]["diag_learned_model"]["used"] is False
    assert qa["status"] == "DRAFT_READY_FOR_PHYSICIAN_REVIEW"


@pytest.mark.parametrize(("mode", "status", "needle"), [
    ("blind", "DRAFT_NEEDS_ATTENTION", "sees no tumour"),
    ("fragment", "DRAFT_READY_FOR_PHYSICIAN_REVIEW", None),
    ("crash", "DRAFT_READY_FOR_PHYSICIAN_REVIEW", None)])
def test_second_method_failures_are_safe(phantoms, tmp_path, fake_lesion_model, mode, status, needle):
    """A blind model is a disagreement (flagged); a fragment or a crash must not damage the contour."""
    ph = phantoms["lung"]
    fake_lesion_model["mode"] = mode
    qa = run_pipeline(ph / "diag_ct", ph / "report.pdf", ph / "planning_ct", tmp_path, PipelineConfig(mode="offline"))
    t = qa["targets"][0]
    assert qa["status"] == status and not t["diag_learned_model"]["used"]
    if needle:
        assert any(needle in b for b in t["blocking_issues"])
    if mode == "fragment":
        assert any("small part" in n for n in t["notes"])
    if mode == "crash":
        assert "simulated model failure" in t["diag_learned_model"]["reason"]
        assert "simulated model failure" in t["learned_finder"]["reason"]
    ev = evaluate_rtstruct(qa["rtstruct"], ph / "planning_ct", ph / "ground_truth/gtv_planning.nii.gz")
    assert ev["dice"] > 0.8  # the contour from the first method is still delivered intact


def test_required_model_missing_is_an_error(phantoms, tmp_path):
    ph = phantoms["lung"]
    with pytest.raises(PipelineError, match="not installed"):
        run_pipeline(ph / "diag_ct", ph / "report.pdf", ph / "planning_ct", tmp_path,
                     PipelineConfig(mode="offline", lesion_model="required"))


def test_model_can_be_switched_off(phantoms, tmp_path, fake_lesion_model):
    ph = phantoms["lung"]
    qa = run_pipeline(ph / "diag_ct", ph / "report.pdf", ph / "planning_ct", tmp_path,
                      PipelineConfig(mode="offline", lesion_model="off"))
    assert fake_lesion_model["calls"] == 0 and qa["lesion_model"] == "not used"


def test_finder_sweeps_the_reported_lung_only(phantoms):
    from damu.fusion.learned_finder import blobs_to_clusters, merge_candidates, sweep_bounds
    from damu.imaging.anatomy import compute_anatomy
    from damu.io.dicom_io import load_ct_series
    from damu.llm.schemas import Finding

    ct = load_ct_series(phantoms["lung"] / "diag_ct")
    anat = compute_anatomy(ct)
    base = dict(finding_id="F1", description="mass", is_target=True, organ="lung", size_mm=[30.0],
                target_rationale="test", confidence=0.9)
    boxes = {}
    for side in ("left", "right"):
        lo, hi = sweep_bounds(ct, anat, Finding(laterality=side, **base), [])
        x = [ct.physical(0, 0, c)[0] for c in (lo[2], hi[2] - 1)]
        boxes[side] = (lo, hi, min(x), max(x))
        assert anat.lungs[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].sum() < 0.75 * anat.lungs.sum()  # one lung, not both
    assert boxes["left"][3] > boxes["right"][3] and boxes["left"][2] > boxes["right"][2]  # LPS: +x is patient left
    k_mid = ct.array.shape[0] // 2
    lo, hi = sweep_bounds(ct, anat, Finding(laterality="right", **base), [k_mid], z_half_mm=20.0)
    assert lo[0] <= k_mid < hi[0] and (hi[0] - lo[0]) * ct.spacing[2] <= 2 * 36.0 + 2 * ct.spacing[2] + 1

    prob = np.zeros((20, 40, 40), np.float32)
    prob[5:12, 10:22, 8:20] = 0.9
    prob[15:16, 30:31, 30:31] = 0.9  # a speck: below the minimum diameter
    clusters = blobs_to_clusters(ct, prob, (3, 100, 100), min_diameter_mm=3.0)
    assert len(clusters) == 1 and sorted(b.k for b in clusters[0]) == list(range(8, 15))
    b = clusters[0][0]
    assert b.rc == (109.5, 107.5, 121.5, 119.5) and abs(b.w_mm - 12 * ct.spacing[0]) < 1e-6

    from damu.llm.schemas import Candidate

    def cand(cid, center, score, labels):
        return Candidate(candidate_id=cid, center_mm=center, extent_mm=[30, 30, 30], slice_indices=[1], labels=labels,
                         n_supporting_slices=1, mean_confidence=0.9, matches_description_votes=1.0, laterality="right",
                         inside_lung_fraction=1.0, infradiaphragmatic=False, core_hu=30.0, shell_hu=-800.0, score=score,
                         referenced_slice_distance_mm=None)

    merged = merge_candidates([cand("C1", [5, 5, 5], 0.9, ["x"]), cand("C2", [100, 0, 0], 0.5, ["y"])],
                              [cand("N1", [0, 0, 0], 0.8, ["3D lesion network"])])
    assert [c.candidate_id for c in merged] == ["N1", "C2"]  # C1 is the same lesion as N1: merged into it
    assert "also found by the image model" in merged[0].labels


def test_device_choice_and_gpu_failure_falls_back_to_cpu(monkeypatch):
    """auto never picks the Apple GPU by itself; a tile that fails on a GPU is repeated on the CPU."""
    torch = pytest.importorskip("torch")
    from damu.imaging import nodule_net

    monkeypatch.setattr(nodule_net, "_device_request", "auto")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert nodule_net._pick_device(torch).type == "cpu"
    monkeypatch.setattr(nodule_net, "_device_request", "mps")
    assert nodule_net._pick_device(torch).type == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert nodule_net._pick_device(torch).type == "cpu"
    with pytest.raises(ValueError):
        nodule_net.set_device("tpu")

    class Net(torch.nn.Module):
        calls = 0

        def forward(self, x):
            Net.calls += 1
            if x.device.type != "cpu":
                raise RuntimeError("operation not supported on this device")
            return torch.stack([x[0, 0] * 0, x[0, 0] * 0 + 1, x[0, 0] * 0 + 3])[None]

    m = nodule_net._Model(net=Net(), device=torch.device("meta"), spacing=np.ones(3), clip=(0.0, 1.0), mean=0.0, std=1.0)
    out = nodule_net._infer(m, torch.zeros(1, 1, 2, 3, 4))
    assert m.device.type == "cpu" and Net.calls == 2
    assert out.shape == (3, 2, 3, 4) and out.argmax(0).min() == 2
    assert abs(float(out.sum(0).mean()) - 1.0) < 1e-5
