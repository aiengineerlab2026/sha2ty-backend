"""Stage 5: the tile, cut from the best part of the corrected photo and made to wrap.

  repeating axis      exactly one repeat (or a whole number of them), phase-shifted so its edge falls where the
                      pattern changes least; the overlap needed for the join is the photo's own next repeat, so the
                      phase and orientation of opposite edges already agree
  non-repeating axis  a representative stretch of the photo; the wrap point is where the photo's later part best
                      matches its start, so the tile repeats only where the photo itself does
  the join            a minimum-error cut through the overlap (dynamic programming), blended across the cut band by
                      band (Laplacian pyramid): low frequencies meet smoothly, fine detail is not doubled (no ghosts)

No motif is median-combined, mirrored or invented: every pixel is the photo's, from one source region. The source
region is the one with the least shadow, glare and blur and the most even light.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .common import lowpass


@dataclass
class Cut:
    tile: np.ndarray
    window: tuple[int, int, int, int]  # x, y, w, h of the source region in the corrected image
    period: tuple[int | None, int | None]
    repeats: tuple[int, int]
    seams: dict = field(default_factory=dict)  # axis → {"position", "error"}


def quality_map(defects: dict[str, np.ndarray], gain: np.ndarray, contrast: np.ndarray | None = None, odd: np.ndarray | None = None) -> np.ndarray:
    q = np.ones(gain.shape, np.float32)
    if odd is not None:
        q *= np.exp(-np.maximum(odd - 1, 0))  # unlike its neighbouring repeats (a stain, wear, a fold)
    if contrast is not None:
        q *= np.exp(-1.5 * np.abs(np.log(contrast)))  # washed out by sheen or blur: needed its contrast restored
    q *= 1 - defects["shadow"].astype(np.float32)
    q *= 1 - defects["glare"].astype(np.float32)
    q *= 1 - 0.6 * defects["blur"].astype(np.float32)
    if "focus" in defects:
        q *= defects["focus"]  # the sharpest part of the photo
    q *= np.exp(-np.abs(np.log(gain)))  # prefer what needed the least correction: the evenly lit part
    return q


def consistency(img: np.ndarray, period: tuple[int | None, int | None]) -> np.ndarray | None:
    """For a repeating pattern: how much each place differs from the same place one repeat away (both ways, both
    axes). Stains, wear, folds and glare differ; the representative repeats do not."""
    px, py = period
    if not px and not py:
        return None
    f = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = np.zeros(img.shape[:2], np.float32)
    n = 0
    for p, axis in ((px, 1), (py, 0)):
        if p:
            for sgn in (1, -1):
                diff += np.linalg.norm(f - np.roll(f, sgn * p, axis=axis), axis=2)
                n += 1
    diff /= n
    size = int(max(px or 0, py or 0))
    diff = cv2.blur(diff, (max(3, size), max(3, size)))
    return diff / (np.median(diff) + 1e-3)


def best_window(q: np.ndarray, ww: int, wh: int) -> tuple[int, int, float]:
    h, w = q.shape
    ww, wh = min(ww, w), min(wh, h)
    integral = cv2.integral(q)
    step_x, step_y = max(4, (w - ww) // 24 or 1), max(4, (h - wh) // 24 or 1)
    best = (0, 0, -1.0)
    for y in range(0, h - wh + 1, step_y):
        for x in range(0, w - ww + 1, step_x):
            s = integral[y + wh, x + ww] - integral[y, x + ww] - integral[y + wh, x] + integral[y, x]
            m = s / (ww * wh)
            # Ties go to the middle (the corners of a photo are where lenses and folds are worst).
            m -= 0.02 * (abs((x + ww / 2) / w - 0.5) + abs((y + wh / 2) / h - 0.5))
            if m > best[2]:
                best = (x, y, float(m))
    return best


def _pyramid_blend(a: np.ndarray, b: np.ndarray, mask: np.ndarray, margin: int) -> np.ndarray:
    """Laplacian-pyramid blend of a and b (mask 1 → a). Levels stay within `margin`, so the band's first column is
    still exactly a and its last exactly b (they meet the tile's other end and its body)."""
    levels = max(1, min(5, int(math.log2(max(2, margin)))))
    ga, gb, gm = [a], [b], [mask]
    for _ in range(levels):
        ga.append(cv2.pyrDown(ga[-1]))
        gb.append(cv2.pyrDown(gb[-1]))
        gm.append(cv2.pyrDown(gm[-1]))
    out = ga[-1] * gm[-1][..., None] + gb[-1] * (1 - gm[-1][..., None])
    for i in range(levels - 1, -1, -1):
        size = (ga[i].shape[1], ga[i].shape[0])
        la = ga[i] - cv2.pyrUp(ga[i + 1], dstsize=size)
        lb = gb[i] - cv2.pyrUp(gb[i + 1], dstsize=size)
        m = gm[i][..., None]
        out = cv2.pyrUp(out, dstsize=size) + la * m + lb * (1 - m)
    return out


def wrap(strip: np.ndarray, length: int, overlap: int) -> tuple[np.ndarray, np.ndarray, float]:
    """A tile of `length` columns that wraps: its first `overlap` columns join the strip's continuation (columns
    length..length+overlap) to its own start along the minimum-error cut. Returns the tile, the cut, and the cut's
    visible jump over the tile's ordinary neighbour differences (≈1: invisible)."""
    f = strip.astype(np.float32)
    h = f.shape[0]
    a, b = f[:, length : length + overlap], f[:, :overlap]
    cost = ((a - b) ** 2).sum(2)
    margin = max(2, overlap // 4)
    cost[:, :margin] = cost[:, -margin:] = 1e12  # the cut stays off the band's edges
    acc = cost.copy()
    for y in range(1, h):
        prev = acc[y - 1]
        acc[y] += np.minimum(np.minimum(np.concatenate([[np.inf], prev[:-1]]), prev), np.concatenate([prev[1:], [np.inf]]))
    seam = np.empty(h, int)
    seam[-1] = int(np.argmin(acc[-1]))
    for y in range(h - 2, -1, -1):
        x = seam[y + 1]
        lo, hi = max(0, x - 1), min(overlap, x + 2)
        seam[y] = lo + int(np.argmin(acc[y, lo:hi]))
    mask = (np.arange(overlap)[None, :] < seam[:, None]).astype(np.float32)
    band = _pyramid_blend(a, b, mask, margin)
    band[:, 0], band[:, -1] = a[:, 0], b[:, -1]
    tile = np.concatenate([band, f[:, overlap:length]], axis=1)
    ys = np.arange(h)
    xl, xr = np.clip(seam - 1, 0, length - 1), np.clip(seam + 1, 0, length - 1)
    jump = ((tile[ys, xr] - tile[ys, xl]) ** 2).sum(1)
    # Against what is ordinary in that same row (a stripe barely changes along itself, a motif's edge a lot).
    usual = ((tile[:, 2:] - tile[:, :-2]) ** 2).sum(2)
    p90 = np.percentile(usual, 90, axis=1) + 1.0
    err = float(np.mean(np.minimum(jump / p90, 10))) if usual.size else 1.0
    return np.clip(tile + 0.5, 0, 255).astype(np.uint8), seam, err


def wrap_length(strip: np.ndarray, lo: int, hi: int, overlap: int) -> int:
    """For a non-repeating axis: the tile length in [lo, hi] whose continuation best matches the start."""
    f = cv2.cvtColor(strip, cv2.COLOR_BGR2LAB).astype(np.float32)
    rows = slice(None, None, max(1, f.shape[0] // 160))
    start = f[rows, :overlap]
    lengths = np.arange(lo, hi + 1, max(1, (hi - lo) // 160 or 1))
    errs = np.array([float(((f[rows, L : L + overlap] - start) ** 2).mean()) for L in lengths if L + overlap <= f.shape[1]])
    if not len(errs):
        return hi
    lengths = lengths[: len(errs)]
    good = np.nonzero(errs <= errs.min() * 1.1)[0]
    return int(lengths[good.max()])  # the longest that matches about as well: less visible repetition


def quiet_phase(img: np.ndarray, period: int, axis: int) -> int:
    """Where within one repeat the pattern changes least across `axis` (the tile's edge goes there)."""
    f = img.astype(np.float32)
    if axis == 1:
        j = ((f[:, 1:] - f[:, :-1]) ** 2).sum(2).mean(0)
    else:
        j = ((f[1:] - f[:-1]) ** 2).sum(2).mean(1)
    n = (len(j) // period) * period
    if n < period:
        return 0
    per = j[:n].reshape(-1, period).mean(0)
    per = np.convolve(np.concatenate([per[-2:], per, per[:2]]), np.ones(5) / 5, "same")[2:-2]
    return int(np.argmin(per))


def cut(img: np.ndarray, kind: str, period: tuple[int | None, int | None], q: np.ndarray, min_side: int = 96) -> Cut:
    """The tile. `period` is the exact repeat in pixels along x and y (None: no repeat that way)."""
    h, w = img.shape[:2]
    px, py = period
    # How long the tile is along each axis (before the join's overlap).
    def length(p: int | None, span: int, other: int | None) -> tuple[int, int, bool]:
        if p:
            k = max(1, math.ceil(min_side / p))
            L = p * k
            o = int(np.clip(round(0.3 * p), 4, 64))
            if L + o > span:
                k = max(1, (span - o) // p)
                L = p * k
            return L, o, True
        if kind == "uniform":
            L = int(min(span * 0.8, 1024))
        elif other:  # along stripes: a representative stretch, several repeats of the other axis long, in the best-lit part
            L = int(np.clip(span * 0.45, 3 * other, span))
        else:
            L = int(span * 0.85)
        o = int(np.clip(round(0.12 * L), 12, 128))
        return min(L, span - o), o, False

    Lx, ox, rx = length(px, w, py)
    Ly, oy, ry = length(py, h, px)
    if Lx < 8 or Ly < 8:
        raise ValueError("The material region is too small for one repeat.")
    x0, y0, _ = best_window(q, Lx + ox, Ly + oy)
    # On a repeating axis the window may start anywhere within the repeat: put the edge where the pattern is quiet.
    if rx and px:
        phase = quiet_phase(img[y0 : y0 + Ly + oy], px, 1)
        x0 = min(w - (Lx + ox), (x0 // px) * px + phase if (x0 // px) * px + phase + Lx + ox <= w else x0)
    if ry and py:
        phase = quiet_phase(img[:, x0 : x0 + Lx + ox], py, 0)
        y0 = min(h - (Ly + oy), (y0 // py) * py + phase if (y0 // py) * py + phase + Ly + oy <= h else y0)
    region = img[y0 : y0 + Ly + oy, x0 : x0 + Lx + ox]
    seams = {}
    # Along a non-repeating axis the wrap point is chosen by matching; along a repeating one it is the repeat.
    if not rx:
        Lx = wrap_length(region, max(16, int(0.6 * Lx)), Lx, ox)
    tile, seam_x, err_x = wrap(region[:, : Lx + ox], Lx, ox)
    seams["x"] = {"error": err_x, "path": seam_x.tolist()}
    region_y = tile.transpose(1, 0, 2)
    if not ry:
        Ly = wrap_length(region_y, max(16, int(0.6 * Ly)), Ly, oy)
    tile_t, seam_y, err_y = wrap(region_y[:, : Ly + oy], Ly, oy)
    tile = np.ascontiguousarray(tile_t.transpose(1, 0, 2))
    seams["y"] = {"error": err_y, "path": seam_y.tolist()}
    reps = (Lx // px if px else 1, Ly // py if py else 1)
    return Cut(tile, (x0, y0, Lx + ox, Ly + oy), (px, py), reps, seams)


def surface_maps(color: np.ndarray, wraps: bool) -> tuple[np.ndarray, np.ndarray]:
    """Approximate relief from the photo (not a measured surface): a tangent-space normal map (glTF, green up) and a
    roughness map (glTF, green channel) from fine brightness detail. Both tile with the colour map when `wraps`."""
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    h, w = gray.shape
    pad = max(8, min(h, w) // 8)
    g = np.pad(gray, pad, mode="wrap" if wraps else "reflect")
    detail = g - lowpass(g, max(2.0, max(h, w) / 96))
    detail = cv2.GaussianBlur(detail, (0, 0), 0.6)
    dx = cv2.Sobel(detail, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(detail, cv2.CV_32F, 0, 1, ksize=3)
    k = 0.6 / (np.percentile(np.hypot(dx, dy), 95) + 1e-4)
    nx, ny, nz = -dx * k, dy * k, np.ones_like(dx)
    n = np.sqrt(nx * nx + ny * ny + nz * nz)
    rgb = np.stack([nx / n, ny / n, nz / n], -1) * 0.5 + 0.5
    normal = (rgb[pad:-pad, pad:-pad] * 255 + 0.5).astype(np.uint8)[..., ::-1]
    d = detail[pad:-pad, pad:-pad]
    d = d / (np.percentile(np.abs(d), 98) + 1e-4)
    rough = (np.clip(0.9 - 0.12 * d, 0.7, 1.0) * 255 + 0.5).astype(np.uint8)
    return np.ascontiguousarray(normal), cv2.merge([rough, rough, rough])
