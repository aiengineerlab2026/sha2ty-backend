"""Stage 4: light. The photograph's illumination is estimated separately from the material and divided out in linear
light (brightness only; colour ratios are kept).

  repeating patterns  the estimate is a box average over exactly one repeat: a whole period of dark and light stripes
                      (or one motif) averages to the material's mean, so real dark stripes are never taken for shadow
  other materials     robust block medians on a coarse grid, smoothed (uniform, directional), or only a gentle
                      2nd-order surface through them (irregular: marble's large veins are real)

Defects are mapped, not painted over: deep shadow (where the correction had to brighten a lot: noise and lost
colour), clipped glare, and blur. Extraction prefers regions without them; only tiny glare specks are filled.
"""

from __future__ import annotations

import cv2
import numpy as np

from .common import luminance, to_linear, to_srgb

GAIN_LIMIT = 3.0


def _box_period(y: np.ndarray, px: int | None, py: int | None) -> np.ndarray:
    h, w = y.shape
    kx = px if px else max(9, w // 10)
    ky = py if py else max(9, h // 10)
    kx, ky = min(kx, w), min(ky, h)
    est = cv2.boxFilter(y, -1, (int(kx), int(ky)), borderType=cv2.BORDER_REFLECT)
    if px and py:
        return est
    # One axis had no repeat: smooth more along it (still only slow light changes).
    return cv2.GaussianBlur(est, (0, 0), sigmaX=(0 if px else w / 20) or 0.1, sigmaY=(0 if py else h / 20) or 0.1)


def _block_medians(y: np.ndarray, blocks: int) -> np.ndarray:
    h, w = y.shape
    gy, gx = max(2, round(blocks * h / max(h, w))), max(2, round(blocks * w / max(h, w)))
    grid = np.zeros((gy, gx), np.float32)
    for i in range(gy):
        for j in range(gx):
            cell = y[i * h // gy : (i + 1) * h // gy, j * w // gx : (j + 1) * w // gx]
            grid[i, j] = np.median(cell)
    return grid


def _poly_surface(grid: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    gy, gx = grid.shape
    yy, xx = np.mgrid[0:gy, 0:gx]
    xn, yn = (xx + 0.5) / gx * 2 - 1, (yy + 0.5) / gy * 2 - 1
    terms = np.stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn], -1).reshape(-1, 6)
    target = np.log(grid.reshape(-1) + 1e-4)
    wts = np.ones_like(target)
    for _ in range(3):  # iteratively reweighted: a few odd blocks (a vein, a knot) do not pull the surface
        coef, *_ = np.linalg.lstsq(terms * wts[:, None], target * wts, rcond=None)
        res = np.abs(terms @ coef - target)
        wts = 1 / np.maximum(res / (np.median(res) + 1e-6), 1)
    h, w = shape
    fy, fx = np.mgrid[0:h, 0:w]
    xf, yf = (fx + 0.5) / w * 2 - 1, (fy + 0.5) / h * 2 - 1
    s = coef[0] + coef[1] * xf + coef[2] * yf + coef[3] * xf * xf + coef[4] * xf * yf + coef[5] * yf * yf
    return np.exp(s).astype(np.float32)


def estimate(img: np.ndarray, kind: str, period: tuple[int | None, int | None]) -> np.ndarray:
    """The illumination (linear luminance), same size as `img`."""
    y = luminance(to_linear(img))
    px, py = period
    if px or py:
        return np.maximum(_box_period(y, px, py), 1e-4)
    if kind == "single":
        return np.maximum(_poly_surface(_block_medians(y, 10), y.shape), 1e-4)
    # Coarser for stone (its large veins are real), finer for plain cloth and leather.
    grid = _block_medians(y, {"uniform": 14, "directional": 10}.get(kind, 7))
    grid = cv2.GaussianBlur(grid, (0, 0), 0.8)
    return np.maximum(cv2.resize(grid, (y.shape[1], y.shape[0]), interpolation=cv2.INTER_CUBIC), 1e-4)


def correct(img: np.ndarray, illum: np.ndarray, strength: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Even out the light; returns the image and the gain applied (1 = untouched). The level kept is that of the
    material's typical lighting (the median), not of its darkest or brightest part."""
    ref = float(np.median(illum))
    gain = np.clip((ref / illum) ** strength, 1 / GAIN_LIMIT, GAIN_LIMIT).astype(np.float32)
    return to_srgb(to_linear(img) * gain[..., None]), gain


def _smooth_free_axes(m: np.ndarray, px: int | None, py: int | None) -> np.ndarray:
    h, w = m.shape[:2]
    if px and py:
        return m
    return cv2.GaussianBlur(m, (0, 0), sigmaX=(0 if px else w / 20) or 0.1, sigmaY=(0 if py else h / 20) or 0.1)


def normalize_periodic(img: np.ndarray, period: tuple[int | None, int | None], along_lines: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For a repeating pattern every window of exactly one repeat holds the same pattern, so its local mean and local
    contrast must be the same everywhere. Both are made so, per channel in linear light: shading (multiplicative),
    sheen and veiling reflections (additive, contrast-lowering) go; the stripes and motifs themselves are untouched.
    Returns the image, the brightness gain (for shadow detection) and the contrast gain (for washed-out areas)."""
    h, w = img.shape[:2]
    px, py = period
    # Along stripes the pattern does not change, so light is measured locally there; across a print's axis with no
    # known repeat it does, so that axis is averaged whole (only light along the repeat is corrected).
    # Along stripes the scale is one repeat too (a sheen band is narrow); a print's free axis is averaged whole.
    rep = max(px or 0, py or 0) or max(9, min(w, h) // 10)
    free_x = max(9, rep) if along_lines else w
    free_y = max(9, rep) if along_lines else h
    kx, ky = int(min(px or free_x, w)), int(min(py or free_y, h))
    lin = to_linear(img)
    smooth = (lambda m: m) if along_lines else (lambda m: _smooth_free_axes(m, px, py))
    mu = smooth(cv2.boxFilter(lin, -1, (kx, ky), borderType=cv2.BORDER_REFLECT))
    y = luminance(lin)
    mu_y = np.maximum(luminance(mu), 1e-4)
    var = smooth(cv2.boxFilter(y * y, -1, (kx, ky), borderType=cv2.BORDER_REFLECT)) - mu_y**2
    sd = np.sqrt(np.maximum(var, 1e-8))
    ref_mu = np.median(mu.reshape(-1, 3), 0)
    ref_sd = float(np.median(sd))
    k = np.clip(ref_sd / sd, 0.6, 1.8).astype(np.float32)
    out = (lin - mu) * k[..., None] + ref_mu
    gain = np.clip(float(np.median(mu_y)) / mu_y, 1 / GAIN_LIMIT, GAIN_LIMIT).astype(np.float32)
    return to_srgb(out), gain, k


def defects(img: np.ndarray, gain: np.ndarray) -> dict[str, np.ndarray]:
    """Masks (True = defect): deep shadow, glare, blur."""
    h, w = img.shape[:2]
    shadow = gain > 1.9
    white = img.min(axis=2)
    clipped = cv2.morphologyEx((white >= 248).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    glare = cv2.dilate(clipped.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    n = 12
    sharp = np.zeros((n, n), np.float32)
    for i in range(n):
        for j in range(n):
            cell = (slice(i * h // n, (i + 1) * h // n), slice(j * w // n, (j + 1) * w // n))
            sharp[i, j] = lap[cell].var() / (gray[cell].var() + 25)
    blur_grid = sharp < 0.35 * np.median(sharp)
    blur = cv2.resize(blur_grid.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    focus = np.clip(sharp / (np.percentile(sharp, 80) + 1e-6), 0.1, 1.0)
    focus = cv2.resize(cv2.GaussianBlur(focus, (0, 0), 0.7), (w, h), interpolation=cv2.INTER_LINEAR)
    return {"shadow": shadow, "glare": glare, "blur": blur, "focus": focus}


def fill_specks(img: np.ndarray, glare: np.ndarray, limit: int = 60) -> np.ndarray:
    """Only tiny glare specks are painted from their surroundings; anything larger is avoided, not invented."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(glare.astype(np.uint8))
    small = np.zeros(glare.shape, np.uint8)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] <= limit:
            small[labels == i] = 255
    return cv2.inpaint(img, small, 3, cv2.INPAINT_TELEA) if small.any() else img
