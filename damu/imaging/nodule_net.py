"""Learned lung-lesion probability from a free, locally-run 3D network.

The network is the open "lung_nodules" nnU-Net published with TotalSegmentator (Apache-2.0 code; weights
provided by BLUEMIND AI, trained on 1353 CT scans). It runs on a plain CPU: Damu never sends it a whole scan,
only a crop around the lesion that the report-guided search has already located: one forward pass of the
network (about 15-35 s on two CPU cores, a second or two on a GPU).

Inference is done here directly (same preprocessing as nnU-Net: resample, clip, normalise) instead of through
nnU-Net's predictor, so that memory is bounded and no worker processes are started. The network is large
(100 M parameters): one 128x192x192 patch needs about 4 GB of RAM on a CPU. Smaller tiles were tried and
rejected: on a real cavitated tumour the network found nothing once it lost the surrounding lung context, so
when memory is short the model is skipped (and the QA report says so) instead of being run degraded.

Optional dependency: `pip install damu[local]` (torch + TotalSegmentator). Nothing here is imported unless used.
"""
from __future__ import annotations

import contextlib
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from damu.io.dicom_io import CTSeries

log = logging.getLogger("damu.nodule_net")
TASK_ID = 913  # TotalSegmentator task "lung_nodules": label 1 = lung, 2 = lung nodule / mass
LUNG_LABEL, NODULE_LABEL = 1, 2
TILE = (128, 192, 192)  # the network's training patch (z, y, x) voxels at 1.25 x 0.74 x 0.74 mm
MIN_FREE_RAM_GB = 3.6  # CPU: activations of one tile; checked against free RAM before each run


class NoduleNetUnavailable(RuntimeError):
    """The optional local model (or its weights) is not installed."""


@dataclass
class CropProbability:
    prob: np.ndarray  # float32 lesion probability on the crop, same grid as the CT
    lung: np.ndarray  # float32 lung probability on the crop
    lo: np.ndarray  # crop origin (k, r, c) in the CT array
    hi: np.ndarray
    tile: tuple[int, int, int] = (0, 0, 0)

    def paste(self, shape) -> np.ndarray:
        full = np.zeros(shape, np.float32)
        full[self.lo[0]:self.hi[0], self.lo[1]:self.hi[1], self.lo[2]:self.hi[2]] = self.prob
        return full


def available() -> bool:
    try:
        import nnunetv2  # noqa: F401
        import torch  # noqa: F401
        import totalsegmentator  # noqa: F401
    except Exception:
        return False
    return True


@dataclass
class _Model:
    net: Any
    device: Any
    spacing: np.ndarray  # network voxel size (z, y, x) mm
    clip: tuple[float, float]
    mean: float
    std: float


_lock = threading.Lock()
_model: _Model | None = None
_device_request = "auto"
DEVICES = ("auto", "cpu", "cuda", "mps")


def set_device(name: str | None) -> None:
    """Where the network runs. auto = an NVIDIA GPU when present, otherwise the CPU.

    "mps" (the GPU of an Apple-silicon Mac) is opt-in: PyTorch has no fast CPU path for 3D convolutions on those
    machines, so the CPU takes minutes per tile there. If a GPU run fails, inference continues on the CPU.
    """
    global _device_request, _model
    name = (name or "auto").lower()
    if name not in DEVICES:
        raise ValueError(f"lesion device must be one of {DEVICES}, not {name!r}")
    with _lock:
        if name != _device_request:
            _device_request, _model = name, None


def device_name() -> str | None:
    """Device the loaded network is on (after a fallback this is "cpu"); None before the first use."""
    return str(_model.device.type) if _model is not None else None


def _pick_device(torch: Any) -> Any:
    want = _device_request
    if want in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if want == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if want in ("cuda", "mps"):
        log.warning("lesion network: %s requested but not available here; using the CPU", want)
    return torch.device("cpu")


def _weights_dir() -> Path:
    from totalsegmentator.config import get_weights_dir
    from totalsegmentator.libs import download_pretrained_weights

    root = Path(get_weights_dir())
    hits = sorted(root.glob("Dataset913_lung_nodules/*3d_fullres"))
    if not hits:
        log.info("downloading lung-nodule network weights (one-off, ~765 MB)")
        download_pretrained_weights(TASK_ID)
        hits = sorted(root.glob("Dataset913_lung_nodules/*3d_fullres"))
    if not hits:
        raise NoduleNetUnavailable("lung-nodule network weights could not be downloaded")
    return hits[0]


def _get_model() -> _Model:
    global _model
    if _model is None:
        if not available():
            raise NoduleNetUnavailable("local lesion model not installed: pip install 'damu[local]'")
        import torch
        import totalsegmentator.nnunet  # noqa: F401  (registers the trainer class the weights were saved with)
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        device = _pick_device(torch)
        p = nnUNetPredictor(perform_everything_on_device=False, device=device, verbose=False, allow_tqdm=False)
        p.initialize_from_trained_model_folder(str(_weights_dir()), use_folds=(0,),
                                               checkpoint_name="checkpoint_final.pth")
        net = p.network
        net.load_state_dict(p.list_of_parameters[0])
        p.list_of_parameters.clear()  # drop the second copy of the weights (~400 MB)
        net.eval().to(device)
        ip = p.plans_manager.foreground_intensity_properties_per_channel["0"]
        _model = _Model(net=net, device=device, spacing=np.array(p.configuration_manager.spacing, float),
                        clip=(float(ip["percentile_00_5"]), float(ip["percentile_99_5"])),
                        mean=float(ip["mean"]), std=max(float(ip["std"]), 1e-8))
    return _model


def _cgroup_limit_bytes() -> int | None:
    """Memory limit of the container this process runs in (cgroup v2 or v1), if any."""
    candidates = [Path("/sys/fs/cgroup/memory.max")]
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            _, controllers, path = line.split(":", 2)
            if controllers == "":
                candidates.append(Path("/sys/fs/cgroup") / path.lstrip("/") / "memory.max")
            elif "memory" in controllers.split(","):
                candidates.append(Path("/sys/fs/cgroup/memory") / path.lstrip("/") / "memory.limit_in_bytes")
    except (OSError, ValueError):
        pass
    limits = []
    for f in candidates:
        with contextlib.suppress(OSError, ValueError):
            limits.append(int(f.read_text()))
    limits = [v for v in limits if 0 < v < 1 << 60]
    return min(limits) if limits else None


def free_ram_gb() -> float:
    """RAM this process can still allocate: host free memory, capped by the container limit minus our own use."""
    try:
        import psutil

        free = float(psutil.virtual_memory().available)
        limit = _cgroup_limit_bytes()
        if limit is not None:
            free = min(free, limit - psutil.Process().memory_info().rss)
    except Exception:
        return float("inf")  # cannot tell: do not block
    return free / 2**30


def enough_memory() -> bool:
    import torch

    return bool(torch.cuda.is_available() or free_ram_gb() >= MIN_FREE_RAM_GB)


def warm_up() -> bool:
    """Load the network now (while little else is in memory). Returns False if it is not usable."""
    if not available():
        return False
    try:
        with _lock:
            _get_model()
            _trim_memory()
    except Exception as e:
        log.warning("local lesion model could not be loaded: %s", e)
        return False
    return True


def crop_bounds(ct: CTSeries, center_idx, half_extent_mm, tile_mm, margin_mm: float = 20.0
                ) -> tuple[np.ndarray, np.ndarray]:
    """Crop box (k, r, c): lesion + margin, and at least one network tile so the network sees lung around it."""
    sp = np.array(ct.spacing[::-1])
    full_mm = np.maximum(2 * (np.asarray(half_extent_mm, float)[::-1] + margin_mm), np.asarray(tile_mm) - 2.0)
    n = np.minimum(np.floor(full_mm / sp).astype(int), ct.array.shape)
    lo = np.round(np.asarray(center_idx, float) - n / 2).astype(int)
    lo = np.clip(lo, 0, np.array(ct.array.shape) - n)
    return lo, lo + n


def _starts(size: int, tile: int, overlap: float = 0.5) -> list[int]:
    if size <= tile:
        return [0]
    n = int(np.ceil((size - tile) / (tile * (1 - overlap)))) + 1
    return sorted({int(round(v)) for v in np.linspace(0, size - tile, n)})


def _infer(m: _Model, t: Any) -> np.ndarray:
    """Softmax probabilities for one tile. A failure on a GPU (unsupported operation, out of memory) moves the
    network to the CPU and repeats the tile, so a run is slower but never lost."""
    import torch

    try:
        return torch.softmax(m.net(t.to(m.device))[0].float(), dim=0).cpu().numpy()
    except (RuntimeError, NotImplementedError) as e:
        if m.device.type == "cpu":
            raise
        log.warning("lesion network failed on %s (%s); continuing on the CPU", m.device.type, str(e)[:200])
        m.net.to("cpu")
        m.device = torch.device("cpu")
        return torch.softmax(m.net(t)[0].float(), dim=0).numpy()


def _forward(m: _Model, x: np.ndarray, tile: tuple[int, int, int], overlap: float = 0.5) -> np.ndarray:
    """Softmax probabilities (3, z, y, x) for a normalised volume, tiled so memory stays bounded."""
    import torch

    pad = [(0, max(0, t - s)) for s, t in zip(x.shape, tile, strict=True)]
    xp = np.pad(x, pad, mode="edge")
    acc = np.zeros((3, *xp.shape), np.float32)
    cnt = np.zeros(xp.shape, np.float32)
    with torch.inference_mode():
        for z0 in _starts(xp.shape[0], tile[0], overlap):
            for y0 in _starts(xp.shape[1], tile[1], overlap):
                for x0 in _starts(xp.shape[2], tile[2], overlap):
                    sl = (slice(z0, z0 + tile[0]), slice(y0, y0 + tile[1]), slice(x0, x0 + tile[2]))
                    out = _infer(m, torch.from_numpy(np.ascontiguousarray(xp[sl]))[None, None])
                    acc[(slice(None), *sl)] += out
                    cnt[sl] += 1
    return (acc / cnt)[:, : x.shape[0], : x.shape[1], : x.shape[2]]


def _trim_memory() -> None:
    import ctypes
    import gc

    gc.collect()
    with contextlib.suppress(OSError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)  # hand freed heap back to the OS before the big allocation


def predict_box(ct: CTSeries, lo, hi, *, overlap: float = 0.5) -> CropProbability:
    """Lesion probability on the box [lo, hi) (k, r, c) of `ct`."""
    from skimage.transform import resize

    lo, hi = np.asarray(lo, int), np.asarray(hi, int)
    if np.any(hi - lo < 8):
        raise ValueError("lesion crop is outside the image")
    with _lock:  # one inference at a time: the network is large
        m = _get_model()
        _trim_memory()
        if not enough_memory():
            raise NoduleNetUnavailable(f"not enough free memory for the local lesion model "
                                       f"({free_ram_gb():.1f} GB free, needs {MIN_FREE_RAM_GB:.1f} GB)")
        crop = np.array(ct.array[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], dtype=np.float32)
        sp = np.array(ct.spacing[::-1])
        shape_net = np.maximum(np.round(np.array(crop.shape) * sp / m.spacing).astype(int), 8)
        x = resize(crop, shape_net, order=3, mode="edge", anti_aliasing=False).astype(np.float32)
        np.clip(x, m.clip[0], m.clip[1], out=x)  # same order of operations as nnU-Net's CTNormalization
        x -= m.mean
        x /= m.std
        probs = _forward(m, x, TILE, overlap)
        out = [resize(probs[i], crop.shape, order=1, mode="edge", anti_aliasing=False).astype(np.float32)
               for i in (NODULE_LABEL, LUNG_LABEL)]
        del probs, x
        _trim_memory()
    return CropProbability(prob=out[0], lung=out[1], lo=lo, hi=hi, tile=TILE)


def lesion_probability(ct: CTSeries, center_idx, half_extent_mm_xyz, *, margin_mm: float = 20.0) -> CropProbability:
    """Lesion probability map on a crop of `ct` around `center_idx` (k, r, c): one tile of context."""
    lo, hi = crop_bounds(ct, center_idx, half_extent_mm_xyz, np.array(TILE) * network_spacing(), margin_mm)
    return predict_box(ct, lo, hi)


def network_spacing() -> np.ndarray:
    with _lock:
        return _get_model().spacing
