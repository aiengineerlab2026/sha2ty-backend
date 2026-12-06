"""The real surface material out of a photo, for a part of a 3D model. Classical computer vision only (OpenCV, NumPy,
Pillow): nothing is generated or invented, every output pixel comes from the photo.

Steps:
1. Geometry: the material's region (a swatch's four corners found on its background, or corners the user placed) is
   warped to a straight-on rectangle, and a small leftover tilt of the pattern is turned out (spectrum orientation).
   Both are one perspective warp from the photo, so the image is resampled once.
2. Light: a smooth shading gradient (a 2nd-order surface fitted to the log brightness) is divided out in linear light,
   and small clipped glare spots are filled from their surroundings. Colours are scaled, never replaced.
3. Mode "tile": each axis is checked for a repeat (FFT autocorrelation, all three Lab channels). A repeating axis is
   cut to exactly one period and every repeat in the photo is aligned and median-combined into it, so the cell is the
   photo's own pattern with noise, shadows and defects voted out. An axis with no repeat (plain cloth, wood grain,
   marble) keeps the photo's full length and is closed with a minimum-error seam (image quilting), so it wraps without
   a visible edge and without blending in ghosts.
   Mode "single": the corrected region as a whole, at its own aspect ratio.
4. A confidence score from how strong and consistent the repeat is, how well the seams meet, how even the material
   is and how much glare/perspective there was. Below REVIEW the caller should ask for manual corners.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageOps

Mode = Literal["tile", "single"]

MAX_SIDE = 2048  # the photo is worked on at most this size; textures leave at most this size
MIN_PERIOD = 8  # px: finer repeats are the weave, kept as detail
MAX_TILT = 15.0  # degrees: larger turns are the pattern's design (twill, argyle), not a tilted photo
REVIEW = 0.6


class TextureError(ValueError):
    pass


@dataclass
class Extraction:
    color: np.ndarray  # BGR uint8
    normal: np.ndarray | None
    roughness: np.ndarray | None
    confidence: float
    reasons: list[str] = field(default_factory=list)
    quad: list[list[float]] = field(default_factory=list)  # region used, corners TL TR BR BL as 0..1 of the photo
    auto_quad: bool = True
    tilt: float = 0.0  # degrees turned out
    period: tuple[float | None, float | None] = (None, None)  # repeat in px of the corrected photo
    repeats: tuple[int, int] = (1, 1)  # how many repeats were combined across / down

    @property
    def needs_review(self) -> bool:
        return self.confidence < REVIEW


# ---------------------------------------------------------------- decoding


def decode(data: bytes) -> np.ndarray:
    """BGR uint8, upright (EXIF orientation applied), at most MAX_SIDE."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            rgb = np.asarray(im)
    except Exception as exc:  # noqa: BLE001 - any decoder failure is the same answer
        raise TextureError("The file is not a readable image.") from exc
    h, w = rgb.shape[:2]
    if min(h, w) < 64:
        raise TextureError("The image is too small. Use a photo at least 64 pixels on each side.")
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    k = MAX_SIDE / max(h, w)
    if k < 1:
        img = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    return img


# ---------------------------------------------------------------- geometry


def _order(pts: np.ndarray) -> np.ndarray:
    """TL, TR, BR, BL."""
    pts = np.asarray(pts, np.float64).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def find_swatch(img: np.ndarray) -> np.ndarray | None:
    """Four corners of a material sample lying on a different background, or None (the material fills the photo).
    A shape inside a pattern (a big square motif) is refused: inside and outside must differ in colour or texture."""
    h, w = img.shape[:2]
    k = 640 / max(h, w)
    small = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    med = float(np.median(gray))
    edges = cv2.Canny(gray, int(max(0, 0.66 * med)), int(min(255, 1.33 * med) + 20))
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total = small.shape[0] * small.shape[1]
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    energy = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        hull = cv2.convexHull(c)
        area = cv2.contourArea(hull)
        if not 0.15 * total <= area <= 0.94 * total:
            continue
        approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        inside = np.zeros(gray.shape, np.uint8)
        cv2.drawContours(inside, [approx], -1, 255, cv2.FILLED)
        ring = cv2.dilate(inside, np.ones((15, 15), np.uint8)) > 0
        inner = cv2.erode(inside, np.ones((15, 15), np.uint8)) > 0
        outside = ~ring
        if inner.sum() < 100 or outside.sum() < 0.03 * total:
            continue
        colour_gap = float(np.linalg.norm(lab[inner].mean(0) - lab[outside].mean(0)))
        e_in, e_out = float(energy[inner].mean()) + 1e-3, float(energy[outside].mean()) + 1e-3
        if colour_gap > 14 or max(e_in / e_out, e_out / e_in) > 2.2:
            return _order(approx.reshape(4, 2) / k)
    return None


def _rect_size(quad: np.ndarray) -> tuple[float, float]:
    tl, tr, br, bl = quad
    return (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2, (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2


def _aspect(quad: np.ndarray, size: tuple[int, int]) -> float | None:
    """The real width/height of a rectangle seen as `quad` by a pinhole camera with square pixels and its principal
    point at the photo's centre (Zhang & He, whiteboard scanning): the focal length follows from the quad, and the
    aspect from it. None when the view is too straight-on for that (then the sides' lengths are right enough)."""
    w, h = size
    u0, v0 = w / 2, h / 2
    tl, tr, br, bl = (np.array([x, y, 1.0]) for x, y in quad)
    m1, m2, m3, m4 = tl, tr, bl, br
    k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
    k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
    n2, n3 = k2 * m2 - m1, k3 * m3 - m1
    if abs(n2[2]) < 1e-6 or abs(n3[2]) < 1e-6:
        return None
    f2 = -((n2[0] * n3[0] - (n2[0] * n3[2] + n2[2] * n3[0]) * u0 + n2[2] * n3[2] * u0 * u0)
           + (n2[1] * n3[1] - (n2[1] * n3[2] + n2[2] * n3[1]) * v0 + n2[2] * n3[2] * v0 * v0)) / (n2[2] * n3[2])
    # A plausible lens only: 0.3 to 5 times the photo's size (wide angle to telephoto).
    if not (0.3 * max(w, h)) ** 2 < f2 < (5 * max(w, h)) ** 2:
        return None
    a_inv = np.linalg.inv(np.array([[math.sqrt(f2), 0, u0], [0, math.sqrt(f2), v0], [0, 0, 1]]))
    q2, q3 = a_inv @ n2, a_inv @ n3
    return float(math.sqrt(np.dot(q2, q2) / np.dot(q3, q3)))


def _homography(quad: np.ndarray, size: tuple[int, int] | None = None) -> tuple[np.ndarray, int, int]:
    w, h = _rect_size(quad)
    ratio = _aspect(quad, size) if size else None
    if ratio and 0.1 < ratio < 10:
        # Keep the sides' resolution, at the rectangle's real proportions.
        area = w * h
        w, h = math.sqrt(area * ratio), math.sqrt(area / ratio)
    w, h = max(16, round(w)), max(16, round(h))
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    return cv2.getPerspectiveTransform(quad.astype(np.float32), dst).astype(np.float64), w, h


def _alignment(gray: np.ndarray, angle: float, box: tuple[int, int]) -> float:
    """How well the picture, turned by `angle` degrees, lines up with the image axes: its strongest repeat along an
    axis, plus how unchanged it stays along its steadiest axis."""
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -angle, 1.0)
    g = cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR)
    bw, bh = box
    g = g[(h - bh) // 2 : (h - bh) // 2 + bh, (w - bw) // 2 : (w - bw) // 2 + bw]
    g = g - _lowpass(g, max(g.shape) / 8)
    g -= g.mean()
    var = float((g * g).mean()) + 1e-9
    spec = np.fft.rfft2(g, s=(2 * bh, 2 * bw))
    ac = np.fft.irfft2(spec * np.conj(spec), s=(2 * bh, 2 * bw))
    rx = ac[0, : bw // 2] / (bh * (bw - np.arange(bw // 2)) * var)
    ry = ac[: bh // 2, 0] / (bw * (bh - np.arange(bh // 2)) * var)
    # The most prominent repeat along each axis (its rise above the lowest point before it): a lattice lined up with
    # the axes repeats exactly along them, a turned one only roughly.
    prom = lambda r: float((r[MIN_PERIOD:] - np.minimum.accumulate(r)[MIN_PERIOD:]).max()) if len(r) > MIN_PERIOD else 0.0  # noqa: E731
    # Lines (stripes, wood grain) lined up with an axis do not change along it: correlation stays high there.
    along = max(float(rx[MIN_PERIOD : bw // 4].mean()), float(ry[MIN_PERIOD : bh // 4].mean()), 0.0)
    return max(prom(rx), prom(ry)) + 0.5 * along  # max, not sum: turned stripes gain a weak second repeat


def tilt(gray: np.ndarray) -> float:
    """The pattern's turn from the image axes, in degrees (counter-clockwise positive as displayed), up to MAX_TILT;
    0 when nothing (marble, plain cloth) lines up better turned than as it is. A direct search: the turn that makes
    the pattern correlate best along the axes, coarse then fine."""
    h, w = gray.shape
    k = 384 / max(h, w)
    g = cv2.resize(gray, (max(32, round(w * k)), max(32, round(h * k))), interpolation=cv2.INTER_AREA).astype(np.float32)
    bw, bh = (int(x) for x in _inscribed(g.shape[1], g.shape[0], math.radians(MAX_TILT)))
    box = (max(16, bw), max(16, bh))
    score = {0.0: _alignment(g, 0.0, box)}
    for a in np.arange(-MAX_TILT, MAX_TILT + 0.01, 1.0):
        score[float(a)] = _alignment(g, float(a), box)
    best = max(score, key=score.get)
    for a in np.arange(best - 0.9, best + 0.91, 0.1):
        if abs(a) <= MAX_TILT:
            score[round(float(a), 2)] = _alignment(g, float(a), box)
    best = max(score, key=score.get)
    # A turn must clearly beat leaving the photo as it is.
    # A turn must clearly beat leaving the photo as it is, and lead to a real repeat (not noise in marble or wood).
    return best if abs(best) >= 0.3 and score[best] >= 0.3 and score[best] - score[0.0] > 0.1 else 0.0


def _inscribed(w: float, h: float, angle: float) -> tuple[float, float]:
    """The largest upright rectangle inside a w×h rectangle turned by `angle` radians."""
    s, c = abs(math.sin(angle)), abs(math.cos(angle))
    long, short = (w, h) if w >= h else (h, w)
    if short <= 2 * s * c * long or abs(s - c) < 1e-10:
        x = 0.5 * short
        return (x / s, x / c) if w >= h else (x / c, x / s)
    c2 = c * c - s * s
    return (w * c - h * s) / c2, (h * c - w * s) / c2


# ---------------------------------------------------------------- light


def _to_linear(bgr: np.ndarray) -> np.ndarray:
    c = bgr.astype(np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0, 1)
    c = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return np.clip(c * 255 + 0.5, 0, 255).astype(np.uint8)


def even_light(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Divide out a smooth shading surface (2nd-order in x, y, fitted to the log brightness of a blurred copy so the
    pattern itself is not fitted). Returns the image and the shading range removed (brightest/darkest, 1 = none)."""
    h, w = img.shape[:2]
    lin = _to_linear(img)
    y = 0.0722 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.2126 * lin[..., 2]
    s = 64 / max(h, w)
    sw, sh = max(8, round(w * s)), max(8, round(h * s))
    small = cv2.resize(y, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), max(sw, sh) / 10)
    yy, xx = np.mgrid[0:sh, 0:sw]
    xn, yn = xx / (sw - 1) * 2 - 1, yy / (sh - 1) * 2 - 1
    terms = np.stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn], -1).reshape(-1, 6)
    coef, *_ = np.linalg.lstsq(terms, np.log(small.reshape(-1) + 1e-4), rcond=None)
    fy, fx = np.mgrid[0:h, 0:w]
    xf, yf = fx / (w - 1) * 2 - 1, fy / (h - 1) * 2 - 1
    surface = coef[1] * xf + coef[2] * yf + coef[3] * xf * xf + coef[4] * xf * yf + coef[5] * yf * yf
    surface -= surface.mean()
    surface = np.clip(surface, math.log(0.4), math.log(2.5))
    shade = np.exp(surface).astype(np.float32)
    return _to_srgb(lin / shade[..., None]), float(shade.max() / shade.min())


def remove_glare(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Fill small clipped, colourless highlights (reflections) from their surroundings. Large ones are reported, not
    filled: there is no material under them to recover. Returns the image and the glare share of the photo."""
    v = img.min(axis=2)  # whiteness: glare is white, a light coloured cloth is not
    clipped = (v >= 248).astype(np.uint8)
    clipped = cv2.morphologyEx(clipped, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # noise speckles are not glare
    k = max(5, (min(img.shape[:2]) // 24) | 1)
    # Brighter than its surroundings, or (a large patch, its own surroundings) than the photo as a whole.
    ref = np.minimum(cv2.medianBlur(v, min(k, 255)), np.uint8(np.median(v)))
    mask = ((clipped > 0) & (v.astype(np.int16) - ref > 25)).astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    share = float((mask > 0).mean())
    if 0 < share < 0.04:
        img = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
    return img, share


# ---------------------------------------------------------------- repeats


def _lowpass(img: np.ndarray, sigma: float) -> np.ndarray:
    """A wide Gaussian blur, done on a small copy (the same result for slow variation, a fraction of the time)."""
    h, w = img.shape[:2]
    k = min(1.0, 8 / max(sigma, 1e-3))
    if k >= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (max(4, round(w * k)), max(4, round(h * k))), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma * k), (w, h), interpolation=cv2.INTER_LINEAR)


def _channels(img: np.ndarray) -> np.ndarray:
    """Lab, each channel zero-mean and with the slow variation (left-over shading) taken out."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab - _lowpass(lab, max(img.shape[:2]) / 8)


def profiles(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalised autocorrelation along x (shift dx, no dy) and along y, over Lab, from the FFT (linear, not circular:
    zero-padded, divided by the overlap)."""
    f = _channels(img)
    h, w = f.shape[:2]
    acx = np.zeros(w // 2 + 1)
    acy = np.zeros(h // 2 + 1)
    var = 0.0
    for c in range(3):
        g = f[..., c].astype(np.float64)
        g -= g.mean()
        var += float((g * g).mean())
        spec = np.fft.rfft2(g, s=(2 * h, 2 * w))
        ac = np.fft.irfft2(spec * np.conj(spec), s=(2 * h, 2 * w))
        acx += ac[0, : w // 2 + 1]
        acy += ac[: h // 2 + 1, 0]
    acx /= h * (w - np.arange(w // 2 + 1)) * (var + 1e-9)
    acy /= w * (h - np.arange(h // 2 + 1)) * (var + 1e-9)
    return acx, acy


@dataclass
class Axis:
    period: float | None  # px, sub-pixel
    strength: float  # the repeat's correlation, 0..1
    repeats: int


def find_period(r: np.ndarray, length: int) -> Axis:
    """The fundamental repeat in an autocorrelation profile: the shortest strong, prominent peak (prominence: how far
    it rises above the lowest point before it, so slow decay along wood grain is not a repeat)."""
    hi = min(len(r) - 2, length // 2)
    if hi <= MIN_PERIOD + 1:
        return Axis(None, 0.0, 1)
    cands = []
    floor = np.minimum.accumulate(r)
    for d in range(MIN_PERIOD, hi + 1):
        if r[d] > r[d - 1] and r[d] >= r[d + 1] and r[d] >= 0.3 and r[d] - floor[d] >= 0.2:
            cands.append(d)
    if not cands:
        return Axis(None, float(max(0.0, r[MIN_PERIOD : hi + 1].max())), 1)
    best = max(r[d] for d in cands)
    d = next(d for d in cands if r[d] >= 0.85 * best)
    a, b, c = r[d - 1], r[d], r[d + 1]
    den = a - 2 * b + c
    p = d + (0.5 * (a - c) / den if den != 0 else 0.0)
    return Axis(float(p), float(b), int(length // p))


def _drift(img: np.ndarray, axis: int, period: float) -> float:
    """Relative change of the repeat across the photo (perspective or a curved surface): the period measured on each
    half, split the other way (keystone) and the same way (foreshortening)."""
    h, w = img.shape[:2]
    halves = [img[: h // 2], img[h // 2 :], img[:, : w // 2], img[:, w // 2 :]]
    found = []
    for part in halves:
        length = part.shape[1] if axis == 1 else part.shape[0]
        if length < 3 * period:
            continue
        px, py = profiles(part)
        a = find_period(px if axis == 1 else py, length)
        if a.period and abs(a.period - period) < 0.3 * period:
            found.append(a.period)
    return float((max(found) - min(found)) / period) if len(found) >= 2 else 0.0


def local_repeats(img: np.ndarray) -> float:
    """For a photo with no repeat overall: the spread of the repeats found in its quarters and centre (relative). A
    pattern that repeats locally, at sizes that change across the photo, was shot at an angle or on a curve; 0 when
    the parts do not repeat either (plain cloth, wood, marble)."""
    h, w = img.shape[:2]
    windows = [img[: h // 2, : w // 2], img[: h // 2, w // 2 :], img[h // 2 :, : w // 2], img[h // 2 :, w // 2 :], img[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]]
    found: list[tuple[float, float]] = []
    for part in windows:
        px, py = profiles(part)
        ax, ay = find_period(px, part.shape[1]), find_period(py, part.shape[0])
        if ax.period and ax.strength >= 0.45:
            found.append((0, ax.period))
        if ay.period and ay.strength >= 0.45:
            found.append((1, ay.period))
    spreads = []
    for axis in (0, 1):
        p = [x for a, x in found if a == axis]
        if len(p) >= 2:
            spreads.append((max(p) - min(p)) / float(np.mean(p)))
    # Repeats in several parts but none overall: the sizes disagree even if no two of one axis were found.
    return max(spreads) if spreads else (0.1 if len(found) >= 3 else 0.0)


def combine(img: np.ndarray, period: float, axis: int) -> tuple[np.ndarray, float, int]:
    """One repeat along `axis` (1: x, 0: y): the photo rescaled so the period is a whole number of pixels, cut into
    repeats, each aligned to the first estimate (phase correlation, sub-pixel) and median-combined. Returns the cell,
    how far the repeats differed from it (0 = identical, relative to the cell's own contrast) and how many there were."""
    if axis == 0:
        cell, spread, n = combine(np.ascontiguousarray(img.transpose(1, 0, 2)), period, 1)
        return np.ascontiguousarray(cell.transpose(1, 0, 2)), spread, n
    h, w = img.shape[:2]
    p = max(MIN_PERIOD, round(period))
    scaled = cv2.resize(img, (max(p, round(w * p / period)), h), interpolation=cv2.INTER_CUBIC if p > period else cv2.INTER_AREA)
    n = scaled.shape[1] // p
    strips = np.stack([scaled[:, i * p : (i + 1) * p] for i in range(n)]).astype(np.float32)
    ref = np.median(strips, axis=0)
    gray_ref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    win = cv2.createHanningWindow((p, h), cv2.CV_32F)
    aligned = []
    for s in strips:
        (dx, dy), _ = cv2.phaseCorrelate(gray_ref, cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), win)
        if abs(dx) < p / 4 and abs(dy) < h / 8:
            m = np.float32([[1, 0, -dx], [0, 1, -dy]])
            s = cv2.warpAffine(s, m, (p, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)
        aligned.append(s)
    stack = np.stack(aligned)
    cell = np.median(stack, axis=0)
    contrast = float(cell.std()) + 1e-3
    spread = float(np.median(np.abs(stack - cell[None]).mean(axis=(1, 2, 3)))) / contrast
    return np.clip(cell + 0.5, 0, 255).astype(np.uint8), spread, n


def close_seam(img: np.ndarray, axis: int) -> tuple[np.ndarray, float]:
    """Make the image wrap along `axis` while changing its pixels in one narrow band only. The wrap point is where the
    photo's later part best matches its start (so wood rings or marble veins meet), the two overlap there, and they
    are joined along the minimum-error cut through the overlap (image quilting). Returns the wrapping image (at least
    half the photo's length) and the cut's error relative to the image's ordinary neighbour differences (≈1:
    invisible)."""
    if axis == 0:
        out, err = close_seam(np.ascontiguousarray(img.transpose(1, 0, 2)), 1)
        return np.ascontiguousarray(out.transpose(1, 0, 2)), err
    h, w = img.shape[:2]
    if w < 64:
        return img, 1.0
    f = img.astype(np.float32)
    rows = slice(None, None, max(1, h // 128))
    usual = float(((f[:, 2:] - f[:, :-2]) ** 2).sum(2).mean()) + 1e-3
    best: tuple[float, np.ndarray] | None = None
    # A wider overlap gives the cut more room (wavy wood grain); the narrowest one that works keeps the most photo.
    for share in (0.1, 0.2, 0.3):
        o = int(np.clip(round(w * share), 8, 256))
        if w < 3 * o:
            break
        start = f[rows, :o]
        # Tile length L: columns L..L+o overlap the first o columns. From half the photo to all of it; the longest
        # within 10% of the best match (more photo, less visible repetition).
        lengths = np.arange(w // 2, w - o + 1, max(1, w // 400))
        errs = np.array([float(((f[rows, L : L + o] - start) ** 2).mean()) for L in lengths])
        length = int(lengths[np.nonzero(errs <= errs.min() * 1.1)[0].max()])
        out, seam = _quilt(f, length, o)
        # How visible the cut is once blended: the jump across it over the photo's usual jump at that distance.
        ys = np.arange(h)
        xl, xr = np.clip(seam - 1, 0, None), np.clip(seam + 1, None, out.shape[1] - 1)
        err = float(((out[ys, xr] - out[ys, xl]) ** 2).sum(1).mean()) / usual
        if best is None or err < best[0] * 0.8:
            best = (err, out)
        if err < 1.5:
            break
    assert best is not None
    return np.clip(best[1] + 0.5, 0, 255).astype(np.uint8), best[0]


def _quilt(f: np.ndarray, length: int, o: int) -> tuple[np.ndarray, np.ndarray]:
    """The tile [0, length) whose first `o` columns are the photo's columns length..length+o and its own first ones,
    joined along the minimum-error vertical cut (dynamic programming), feathered over a couple of pixels."""
    h = f.shape[0]
    a, b = f[:, length : length + o], f[:, :o]
    cost = ((a - b) ** 2).sum(2)
    acc = cost.copy()
    for y in range(1, h):
        prev = acc[y - 1]
        left = np.concatenate([[np.inf], prev[:-1]])
        right = np.concatenate([prev[1:], [np.inf]])
        acc[y] += np.minimum(np.minimum(left, prev), right)
    seam = np.empty(h, int)
    seam[-1] = int(np.argmin(acc[-1]))
    for y in range(h - 2, -1, -1):
        x = seam[y + 1]
        lo, hi = max(0, x - 1), min(o, x + 2)
        seam[y] = lo + int(np.argmin(acc[y, lo:hi]))
    mask = (np.arange(o)[None, :] < seam[:, None]).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (0, 0), 1.5)[..., None]
    band = mask * a + (1 - mask) * b
    return np.concatenate([band, f[:, o:length]], axis=1), seam


def wrap_error(img: np.ndarray) -> float:
    """How visible the tile's own edges are when repeated: the jump across each wrap over the usual neighbour jump."""
    f = img.astype(np.float32)
    usual_x = float(((f[:, 1:] - f[:, :-1]) ** 2).sum(2).mean()) + 1e-3
    usual_y = float(((f[1:] - f[:-1]) ** 2).sum(2).mean()) + 1e-3
    jump_x = float(((f[:, 0] - f[:, -1]) ** 2).sum(1).mean())
    jump_y = float(((f[0] - f[-1]) ** 2).sum(1).mean())
    return max(jump_x / usual_x, jump_y / usual_y)


def evenness(img: np.ndarray) -> float:
    """1 when the material looks the same everywhere (a texture), lower when parts differ (a photo of a scene, a fold,
    a different object in the frame): spread of 4×4 block colours and contrasts."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    means, stds = [], []
    for i in range(4):
        for j in range(4):
            block = lab[i * h // 4 : (i + 1) * h // 4, j * w // 4 : (j + 1) * w // 4]
            means.append(block.reshape(-1, 3).mean(0))
            stds.append(block[..., 0].std())
    spread = float(np.linalg.norm(np.array(means) - np.mean(means, 0), axis=1).mean())
    stds = np.array(stds)
    cv = float(stds.std() / (stds.mean() + 1))
    return float(np.clip(1 - max(0.0, spread - 4) / 20 - max(0.0, cv - 0.25), 0, 1))


# ---------------------------------------------------------------- surface maps


def surface_maps(color: np.ndarray, wraps: bool) -> tuple[np.ndarray, np.ndarray]:
    """A tangent-space normal map (OpenGL / glTF: green up) and a roughness map (glTF: green channel) from the
    texture's fine relief: brightness above its local average reads as raised and slightly smoother. Both tile with
    the colour map when `wraps`."""
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    h, w = gray.shape
    pad = max(8, min(h, w) // 8)
    mode = "wrap" if wraps else "reflect"
    g = np.pad(gray, pad, mode=mode)
    sigma = max(2.0, max(h, w) / 96)
    detail = g - _lowpass(g, sigma)
    detail = cv2.GaussianBlur(detail, (0, 0), 0.6)
    dx = cv2.Sobel(detail, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(detail, cv2.CV_32F, 0, 1, ksize=3)
    scale = 1.0 / (np.percentile(np.hypot(dx, dy), 95) + 1e-4)
    nx, ny, nz = -dx * scale * 0.6, dy * scale * 0.6, np.ones_like(dx)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    rgb = np.stack([nx / norm, ny / norm, nz / norm], -1) * 0.5 + 0.5
    normal = (rgb[pad:-pad, pad:-pad] * 255 + 0.5).astype(np.uint8)[..., ::-1]  # to BGR
    d = detail[pad:-pad, pad:-pad]
    d = d / (np.percentile(np.abs(d), 98) + 1e-4)
    rough = np.clip(0.9 - 0.12 * d, 0.7, 1.0)
    rough8 = (rough * 255 + 0.5).astype(np.uint8)
    return np.ascontiguousarray(normal), cv2.merge([rough8, rough8, rough8])


# ---------------------------------------------------------------- pipeline


def _cap(img: np.ndarray, side: int = MAX_SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    k = side / max(h, w)
    return cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else img


def _upsize(img: np.ndarray, short: int = 256) -> np.ndarray:
    """A tiny repeat is enlarged (cubic, across its wrap so the edges still meet) so the GPU's filtering has pixels to
    work with; no detail is made up."""
    h, w = img.shape[:2]
    k = short / min(h, w)
    if k <= 1:
        return img
    nw, nh = round(w * k), round(h * k)
    pad = 4
    big = cv2.resize(np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="wrap"), None, fx=nw / w, fy=nh / h, interpolation=cv2.INTER_CUBIC)
    oy, ox = round(pad * nh / h), round(pad * nw / w)
    return np.ascontiguousarray(big[oy : oy + nh, ox : ox + nw])


def _quiet_edges(img: np.ndarray) -> np.ndarray:
    """Roll a wrapping tile so its edges fall where the picture changes least (between motifs, not through them):
    the tile is the same, but its border is not where filtering and mip-mapping are weakest."""
    f = img.astype(np.float32)
    jx = ((np.roll(f, -1, 1) - f) ** 2).sum(2).mean(0)
    jy = ((np.roll(f, -1, 0) - f) ** 2).sum(2).mean(1)
    return np.ascontiguousarray(np.roll(img, (-(int(np.argmin(jy)) + 1), -(int(np.argmin(jx)) + 1)), axis=(0, 1)))


def _score(x: float, lo: float, hi: float) -> float:
    """0 at `lo`, 1 at `hi` (either order)."""
    return float(np.clip((x - lo) / (hi - lo), 0, 1))


def extract(
    data: bytes | np.ndarray,
    mode: Mode = "tile",
    quad: list[list[float]] | None = None,
    light: bool = True,
    glare: bool = True,
    maps: bool = True,
) -> Extraction:
    photo = data if isinstance(data, np.ndarray) else decode(data)
    h, w = photo.shape[:2]
    reasons: list[str] = []

    # 1. Geometry: region → straight-on rectangle, then the pattern's tilt, as one warp.
    auto = quad is None
    if quad is not None:
        q = np.array(quad, np.float64).reshape(4, 2)
        if not np.all((q >= -0.01) & (q <= 1.01)):
            raise TextureError("The corners must lie inside the photo.")
        region = _order(q * [w - 1, h - 1])
        if cv2.contourArea(region.astype(np.float32)) < 0.01 * w * h:
            raise TextureError("The marked area is too small. Drag the corners around more of the material.")
    else:
        region = find_swatch(photo)
        if region is None:
            region = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)
    hom, rw, rh = _homography(region, (w, h))
    straight = cv2.warpPerspective(photo, hom, (rw, rh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    turn = tilt(cv2.cvtColor(straight, cv2.COLOR_BGR2GRAY))
    if turn:
        a = math.radians(turn)
        cw, ch = _inscribed(rw, rh, a)
        rot = np.vstack([cv2.getRotationMatrix2D((rw / 2, rh / 2), -turn, 1.0), [0, 0, 1]])
        crop = np.array([[1, 0, -(rw - cw) / 2], [0, 1, -(rh - ch) / 2], [0, 0, 1]])
        hom = crop @ rot @ hom
        rw, rh = max(16, int(cw)), max(16, int(ch))
    corners = np.float64([[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]])
    used = cv2.perspectiveTransform(corners[None], np.linalg.inv(hom))[0]
    img = cv2.warpPerspective(photo, hom, (rw, rh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) if turn else straight

    # 2. Light.
    glare_share = 0.0
    if glare:
        img, glare_share = remove_glare(img)
    shading = 1.0
    if light:
        img, shading = even_light(img)
    if glare_share >= 0.04:
        reasons.append("Strong reflections cover part of the material. Retake the photo without direct light on it.")
    if shading > 4:
        reasons.append("Strong shadows across the photo. Light the material evenly.")

    # Shading is divided out; only very strong shading (near the correction's limit) costs confidence.
    scores: list[float] = [1 - _score(glare_share, 0.01, 0.08), 1 - _score(shading, 3.5, 6.0)]
    even = evenness(img)
    period: tuple[float | None, float | None] = (None, None)
    repeats = (1, 1)

    if mode == "single":
        out = img
        scores.append(0.85 if (not auto or find_swatch(photo) is not None) else 0.75)
    else:
        px, py = profiles(img)
        ax, ay = find_period(px, img.shape[1]), find_period(py, img.shape[0])
        period = (ax.period, ay.period)
        out = img
        if ax.period or ay.period:
            drifts = [_drift(img, 1, ax.period)] if ax.period else []
            if ay.period:
                drifts.append(_drift(img, 0, ay.period))
            drift = max(drifts)
            if drift > 0.04:
                reasons.append("The pattern gets smaller towards one side: the photo was taken at an angle. Drag the corners onto the pattern's real corners.")
            scores.append(1 - _score(drift, 0.02, 0.08))
        spreads = []
        nx = ny = 1
        if ax.period:
            out, spread, nx = combine(out, ax.period, 1)
            spreads.append(spread)
            scores.append(_score(ax.strength, 0.3, 0.75) * (1 if nx >= 3 else 0.7))
        if ay.period:
            out, spread, ny = combine(out, ay.period, 0)
            spreads.append(spread)
            scores.append(_score(ay.strength, 0.3, 0.75) * (1 if ny >= 3 else 0.7))
        if spreads:
            spread = max(spreads)
            scores.append(1 - _score(spread, 0.35, 0.9))
            if spread > 0.6:
                reasons.append("The repeats in the photo do not match well (folds, curves or an angle). Mark a flat area of the material.")
        repeats = (nx, ny)
        if not ax.period:
            out, err = close_seam(out, 1)
            scores.append(1 - _score(err, 1.8, 5))
        if not ay.period:
            out, err = close_seam(out, 0)
            scores.append(1 - _score(err, 1.8, 5))
        if not ax.period and not ay.period:
            # No repeat: fine for plain cloth, wood and stone, as long as the frame holds only the material.
            scores.append(_score(even, 0.35, 0.8))
            spread = local_repeats(img)
            if spread > 0.04:
                scores.append(0.2)
                reasons.append("The pattern gets smaller towards one side: the photo was taken at an angle. Drag the corners onto the pattern's real corners.")
            if even < 0.5:
                reasons.append("No repeating pattern found and the photo is uneven. Mark only the material, without its surroundings.")
        out = _upsize(_quiet_edges(out))
        if wrap_error(out) > 6:
            reasons.append("The tile's edges may show when repeated.")
            scores.append(0.4)

    out = _cap(out)
    confidence = round(float(0.5 * min(scores) + 0.5 * float(np.mean(scores))), 3)
    if confidence < REVIEW and not reasons:
        reasons.append("The material could not be read reliably. Drag the corners around a flat, evenly lit area of it.")
    normal = rough = None
    if maps:
        normal, rough = surface_maps(out, wraps=mode == "tile")
    quad_out = [[float(x / (w - 1)), float(y / (h - 1))] for x, y in used]
    return Extraction(out, normal, rough, confidence, reasons, quad_out, auto, float(turn), period, repeats)


def encode(img: np.ndarray, kind: Literal["jpg", "png"]) -> bytes:
    ok, buf = cv2.imencode(".jpg" if kind == "jpg" else ".png", img, [cv2.IMWRITE_JPEG_QUALITY, 92] if kind == "jpg" else [])
    if not ok:
        raise TextureError("Could not encode the texture.")
    return buf.tobytes()
