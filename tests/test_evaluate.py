"""The five agreement metrics on shapes whose answers are known in closed form."""
import numpy as np
import pytest

from damu.qa.evaluate import compare


def _ball(shape, centre, radius_mm, spacing_zyx):
    z, y, x = np.indices(shape)
    d2 = sum(((a - c) * s) ** 2 for a, c, s in zip((z, y, x), centre, spacing_zyx, strict=True))
    return d2 <= radius_mm ** 2


def test_identical_masks_score_perfectly():
    m = _ball((40, 60, 60), (20, 30, 30), 12, (2.0, 1.0, 1.0))
    r = compare(m, m, (1.0, 1.0, 2.0))
    assert r["dice"] == 1.0 and r["volume_ratio"] == 1.0
    assert r["hd95_mm"] == 0.0 and r["mda_mm"] == 0.0 and r["centroid_error_mm"] == 0.0
    assert r["mda_mm"] == r["msd_mm"]


def test_concentric_balls_differ_by_the_radius_gap():
    sp = (1.0, 1.0, 1.0)
    small, big = _ball((70, 70, 70), (35, 35, 35), 15, sp), _ball((70, 70, 70), (35, 35, 35), 18, sp)
    r = compare(big, small, sp)
    assert r["volume_ratio"] == pytest.approx((18 / 15) ** 3, rel=0.03)  # larger prediction -> VR > 1
    assert r["dice"] == pytest.approx(2 * 15 ** 3 / (15 ** 3 + 18 ** 3), abs=0.01)
    assert r["mda_mm"] == pytest.approx(3.0, abs=0.5) and r["hd95_mm"] == pytest.approx(3.0, abs=0.8)
    assert r["centroid_error_mm"] < 0.1
    assert compare(small, big, sp)["volume_ratio"] < 1.0


def test_shifted_ball_uses_voxel_spacing():
    sp_zyx = (2.5, 1.0, 1.0)
    a = _ball((40, 80, 80), (20, 40, 40), 14, sp_zyx)
    b = _ball((40, 80, 80), (22, 40, 40), 14, sp_zyx)  # 2 slices of 2.5 mm = 5 mm along z
    r = compare(a, b, (1.0, 1.0, 2.5))
    assert r["centroid_error_mm"] == pytest.approx(5.0, abs=0.3)
    assert r["volume_ratio"] == pytest.approx(1.0, abs=0.02)
    assert 0 < r["mda_mm"] < r["hd95_mm"] <= 5.5


def test_empty_prediction_reports_overlap_and_ratio_only():
    ref = _ball((20, 30, 30), (10, 15, 15), 6, (1.0, 1.0, 1.0))
    r = compare(np.zeros_like(ref), ref, (1.0, 1.0, 1.0))
    assert r["dice"] == 0.0 and r["volume_ratio"] == 0.0 and "hd95_mm" not in r


def test_holm_correction():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("compare_stats", Path(__file__).parents[1] / "scripts/rider/compare_stats.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert mod.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
