"""Slice rendering for vision models and human review overlays."""
from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from skimage import measure

from damu.io.dicom_io import CTSeries


@dataclass(frozen=True)
class Window:
    name: str
    level: float
    width: float


WINDOWS = {
    "lung": Window("lung", -600, 1500),
    "soft_tissue": Window("soft tissue", 50, 400),
    "liver": Window("liver", 80, 200),
    "bone": Window("bone", 400, 1800),
    "brain": Window("brain", 40, 80),
}

ORGAN_WINDOW = {"lung": "lung", "liver": "liver", "brain": "brain", "bone": "bone"}


def window_for(organ: str | None, attenuation: str | None = None) -> Window:
    key = ORGAN_WINDOW.get((organ or "").lower(), "soft_tissue")
    return WINDOWS[key]


def canonical(ct: CTSeries, arr2d: np.ndarray) -> np.ndarray:
    """Re-orient a stored slice (or slice crop) to radiological display convention."""
    flip_lr, flip_ud = ct.display_flips
    if flip_lr:
        arr2d = arr2d[:, ::-1]
    if flip_ud:
        arr2d = arr2d[::-1, :]
    return np.ascontiguousarray(arr2d)


def to_uint8(hu: np.ndarray, w: Window) -> np.ndarray:
    lo = w.level - w.width / 2
    return (np.clip((hu - lo) / w.width, 0, 1) * 255).astype(np.uint8)


def render_slice(ct: CTSeries, k: int, w: Window, target_px: int = 768) -> tuple[bytes, np.ndarray]:
    """PNG bytes (square-pixel, radiological convention) + the uint8 image actually encoded.

    The slice is resampled to isotropic display pixels so a bounding box normalised to the image
    maps back linearly to row/column indices of the CT slice.
    """
    img = canonical(ct, to_uint8(ct.array[k], w))
    dx, dy = ct.spacing[0], ct.spacing[1]
    h_mm, w_mm = img.shape[0] * dy, img.shape[1] * dx
    scale = target_px / max(h_mm, w_mm)
    size = (max(1, round(w_mm * scale)), max(1, round(h_mm * scale)))  # (width, height)
    disp = cv2.resize(img, size, interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", disp)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes(), disp


def decode_png(data: bytes) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError("could not decode PNG")
    return arr


def overlay_montage(ct: CTSeries, mask: np.ndarray, w: Window, *, max_tiles: int = 9, title: str = "",
                    color=(255, 40, 40), extra_masks: list[tuple[np.ndarray, tuple[int, int, int]]] | None = None,
                    crop_margin_mm: float = 40.0) -> bytes:
    """Grid of axial tiles through the structure, cropped around it, contour drawn in colour."""
    ks = np.nonzero(mask.any(axis=(1, 2)))[0]
    if len(ks) == 0:
        raise ValueError("empty mask")
    picks = np.unique(np.linspace(ks.min(), ks.max(), min(max_tiles, len(ks))).round().astype(int))
    rr, cc = np.nonzero(mask.any(axis=0))
    dx, dy = ct.spacing[0], ct.spacing[1]
    r0 = max(0, int(rr.min() - crop_margin_mm / dy)); r1 = min(mask.shape[1], int(rr.max() + crop_margin_mm / dy) + 1)
    c0 = max(0, int(cc.min() - crop_margin_mm / dx)); c1 = min(mask.shape[2], int(cc.max() + crop_margin_mm / dx) + 1)
    tile = 256
    tiles = []
    for k in picks:
        g = canonical(ct, to_uint8(ct.array[k, r0:r1, c0:c1], w))
        rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
        extent_mm = max((r1 - r0) * dy, (c1 - c0) * dx)
        h, wd = round((r1 - r0) * dy * tile / extent_mm), round((c1 - c0) * dx * tile / extent_mm)
        rgb = cv2.resize(rgb, (wd, h), interpolation=cv2.INTER_CUBIC)
        fy, fx = h / (r1 - r0), wd / (c1 - c0)
        layers = [(mask, color)] + list(extra_masks or [])
        for m, col in layers:
            for c in measure.find_contours(np.pad(canonical(ct, m[k, r0:r1, c0:c1]), 1).astype(float), 0.5):
                pts = np.stack([(c[:, 1] - 1 + 0.5) * fx, (c[:, 0] - 1 + 0.5) * fy], axis=1)
                cv2.polylines(rgb, [pts.round().astype(np.int32)], True, col, 1, cv2.LINE_AA)
        canvas = np.zeros((tile, tile, 3), np.uint8)
        canvas[:h, :wd] = rgb
        cv2.putText(canvas, f"slice {k}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1, cv2.LINE_AA)
        tiles.append(canvas)
    ncol = int(np.ceil(np.sqrt(len(tiles))))
    nrow = int(np.ceil(len(tiles) / ncol))
    while len(tiles) < nrow * ncol:
        tiles.append(np.zeros((tile, tile, 3), np.uint8))
    grid = np.vstack([np.hstack(tiles[i * ncol:(i + 1) * ncol]) for i in range(nrow)])
    if title:
        bar = np.zeros((22, grid.shape[1], 3), np.uint8)
        cv2.putText(bar, title[:110], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        grid = np.vstack([bar, grid])
    ok, buf = cv2.imencode(".png", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    return buf.tobytes()


def draw_boxes(png: bytes, boxes: list[tuple[list[int], str, tuple[int, int, int]]]) -> bytes:
    """Debug view: draw [ymin,xmin,ymax,xmax] (0-1000) boxes on a rendered slice."""
    img = decode_png(png)
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    H, W = rgb.shape[:2]
    for box, label, col in boxes:
        y0, x0, y1, x1 = box
        p0 = (int(x0 / 1000 * W), int(y0 / 1000 * H))
        p1 = (int(x1 / 1000 * W), int(y1 / 1000 * H))
        cv2.rectangle(rgb, p0, p1, col, 2)
        cv2.putText(rgb, label[:40], (p0[0], max(12, p0[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", rgb)
    return buf.tobytes()


def png_bytes_to_file(data: bytes, path) -> None:
    with io.open(path, "wb") as f:
        f.write(data)
