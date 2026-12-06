"""Shared pieces of the texture pipeline: decoding, colour space, filters, and the per-stage trace (debug images and
metrics, returned to the Texture Studio and written by scripts/texture_report.py)."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 2048  # photos are worked on, and textures leave, at most this size
WORK = 768  # analysis (orientation, repeats, tracking) runs on a copy at most this size
MIN_PERIOD = 6  # px at analysis size: finer repeats are the weave, kept as detail


class TextureError(ValueError):
    pass


@dataclass
class Stage:
    id: str
    title: str
    image: np.ndarray | None
    metrics: dict[str, Any] = field(default_factory=dict)


class Trace:
    """What each stage did: a picture (only when asked for, they cost time) and its numbers."""

    def __init__(self, images: bool):
        self.images = images
        self.stages: list[Stage] = []

    def add(self, sid: str, title: str, image: np.ndarray | None = None, **metrics: Any) -> None:
        self.stages.append(Stage(sid, title, image if self.images else None, {k: _plain(v) for k, v in metrics.items()}))

    def metrics(self, sid: str) -> dict[str, Any]:
        return next((s.metrics for s in self.stages if s.id == sid), {})


def _plain(v: Any) -> Any:
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def decode(data: bytes) -> np.ndarray:
    """BGR uint8, upright (EXIF orientation applied), at most MAX_SIDE."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    except Exception as exc:  # noqa: BLE001 - any decoder failure is the same answer
        raise TextureError("The file is not a readable image.") from exc
    h, w = rgb.shape[:2]
    if min(h, w) < 64:
        raise TextureError("The image is too small. Use a photo at least 64 pixels on each side.")
    return fit(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), MAX_SIDE)


def fit(img: np.ndarray, side: int) -> np.ndarray:
    h, w = img.shape[:2]
    k = side / max(h, w)
    return cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA) if k < 1 else img


def to_linear(bgr: np.ndarray) -> np.ndarray:
    c = bgr.astype(np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0, 1)
    c = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return np.clip(c * 255 + 0.5, 0, 255).astype(np.uint8)


def luminance(lin: np.ndarray) -> np.ndarray:
    return (0.0722 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.2126 * lin[..., 2]).astype(np.float32)


def lowpass(img: np.ndarray, sigma: float) -> np.ndarray:
    """A wide Gaussian blur, done on a small copy (the same result for slow variation, a fraction of the time)."""
    h, w = img.shape[:2]
    k = min(1.0, 8 / max(sigma, 1e-3))
    if k >= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (max(4, round(w * k)), max(4, round(h * k))), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma * k), (w, h), interpolation=cv2.INTER_LINEAR)


def feature(img: np.ndarray, sigma: float) -> np.ndarray:
    """One float channel that carries the pattern: the high-passed Lab colour projected on its main direction (so a
    red/green stripe of equal brightness still shows), zero-mean, unit variance."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    hp = lab - lowpass(lab, sigma)
    flat = hp.reshape(-1, 3)
    sample = flat[:: max(1, len(flat) // 20000)]
    cov = np.cov(sample.T) + np.eye(3) * 1e-6
    _, vecs = np.linalg.eigh(cov)
    f = (flat @ vecs[:, -1]).reshape(hp.shape[:2]).astype(np.float32)
    f -= f.mean()
    return f / (f.std() + 1e-6)


def order(pts: np.ndarray) -> np.ndarray:
    """TL, TR, BR, BL."""
    pts = np.asarray(pts, np.float64).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def inscribed(w: float, h: float, angle: float) -> tuple[float, float]:
    """The largest upright rectangle inside a w×h rectangle turned by `angle` radians."""
    s, c = abs(math.sin(angle)), abs(math.cos(angle))
    long, short = (w, h) if w >= h else (h, w)
    if s < 1e-9:
        return w, h
    if short <= 2 * s * c * long or abs(s - c) < 1e-10:
        x = 0.5 * short
        return (x / s, x / c) if w >= h else (x / c, x / s)
    c2 = c * c - s * s
    return (w * c - h * s) / c2, (h * c - w * s) / c2


def ramp(x: float, lo: float, hi: float) -> float:
    """0 at `lo`, 1 at `hi` (either order), clipped."""
    return float(np.clip((x - lo) / (hi - lo), 0, 1))


def thumb(img: np.ndarray, side: int = 640) -> np.ndarray:
    if img.dtype != np.uint8:
        f = img.astype(np.float32)
        lo, hi = np.percentile(f, 1), np.percentile(f, 99)
        img = np.clip((f - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return fit(img, side)


def encode(img: np.ndarray, kind: str = "jpg", quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg" if kind == "jpg" else ".png", img, [cv2.IMWRITE_JPEG_QUALITY, quality] if kind == "jpg" else [])
    if not ok:
        raise TextureError("Could not encode the texture.")
    return buf.tobytes()
