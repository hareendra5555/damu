import json
import os
from pathlib import Path

import pytest

os.environ["DAMU_ENV_FILE"] = ""  # tests never read a developer's .env (it may hold real API keys)

from damu.phantom import make_phantom


@pytest.fixture(scope="session")
def phantoms(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("phantoms")
    out = {}
    for case in ("lung", "liver"):
        make_phantom(root / case, case)
        out[case] = root / case
    return out


@pytest.fixture(scope="session")
def truth(phantoms):
    return {c: json.loads((p / "ground_truth" / "truth.json").read_text()) for c, p in phantoms.items()}


@pytest.fixture(autouse=True)
def _no_real_lesion_model(monkeypatch, request):
    """Tests must be fast and identical with or without the optional local model (torch) installed.
    Tests that exercise the integration install their own fake via the `fake_lesion_model` fixture."""
    from damu.imaging import nodule_net

    if "fake_lesion_model" not in request.fixturenames:
        monkeypatch.setattr(nodule_net, "available", lambda: False)
    monkeypatch.setenv("DAMU_LESION_MODEL", "off")  # service worker processes read settings from the environment


@pytest.fixture
def fake_lesion_model(monkeypatch):
    """Stand-in for the local lesion network: 'sees' compact soft-tissue blobs that are surrounded by lung.
    behaviour["mode"]: "good" (default), "blind" (sees nothing), "fragment" (a sliver of each blob), "crash"."""
    import numpy as np
    from scipy import ndimage

    from damu.imaging import nodule_net

    behaviour = {"mode": "good", "calls": 0, "sweeps": 0}

    def predict_box(ct, lo, hi, *, overlap=0.5):
        behaviour["calls"] += 1
        if behaviour["mode"] == "crash":
            raise RuntimeError("simulated model failure")
        lo, hi = np.asarray(lo, int), np.asarray(hi, int)
        crop = np.asarray(ct.array[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], float)
        vox_cc = float(np.prod(ct.spacing)) / 1000
        prob = np.zeros(crop.shape, np.float32)
        lab, n = ndimage.label(ndimage.binary_erosion(crop > -300, iterations=1))
        for i, sl in enumerate(ndimage.find_objects(lab), start=1):
            touches = any(s_.start == 0 or s_.stop == dim for s_, dim in zip(sl, crop.shape, strict=True))
            comp = lab[sl] == i
            if behaviour["mode"] == "blind" or touches or not 0.2 < comp.sum() * vox_cc < 300:
                continue  # chest wall / mediastinum reach the crop edge; a lesion in lung does not
            if behaviour["mode"] == "fragment":
                comp = comp.copy()
                comp[:, :, : comp.shape[2] * 3 // 4] = False
                comp[: comp.shape[0] // 2] = False
            prob[sl][comp] = 0.95
        return nodule_net.CropProbability(prob=prob, lung=(crop < -500).astype(np.float32), lo=lo, hi=hi)

    def lesion_probability(ct, center_idx, half_extent_mm_xyz, *, margin_mm=20.0):
        sp = np.array(ct.spacing[::-1])
        half = (np.asarray(half_extent_mm_xyz, float)[::-1] + margin_mm) / sp
        c = np.asarray(center_idx, float)
        lo = np.maximum(np.floor(c - half).astype(int), 0)
        hi = np.minimum(np.ceil(c + half).astype(int) + 1, ct.array.shape)
        return predict_box(ct, lo, hi)

    def sweep(ct, lo, hi, *, overlap=0.5):
        behaviour["sweeps"] += 1
        return predict_box(ct, lo, hi, overlap=overlap)

    monkeypatch.setattr(nodule_net, "available", lambda: True)
    monkeypatch.setattr(nodule_net, "warm_up", lambda: True)
    monkeypatch.setattr(nodule_net, "lesion_probability", lesion_probability)
    monkeypatch.setattr(nodule_net, "predict_box", sweep)
    return behaviour
