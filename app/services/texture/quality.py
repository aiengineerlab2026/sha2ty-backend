"""Stage 6: independent quality checks. Each is measured on its own and judged on its own: a strong pattern score
never makes up for a broken seam or a distortion that was not corrected. A failed critical check blocks automatic
use; the person can still approve the result after looking at it (the Studio asks them to).

  pattern     the tile is the photo's repeat: it matches the photo's other repeats (periodic) or the photo's colour
              statistics and spectrum (stochastic)
  geometry    after correction the repeat is straight and evenly spaced across the photo
  seams       no jump at the tile's wrap or inside its joins, in colour, gradient or average brightness, both ways
  colour      the tile's colour is the material's (in the photo's well-lit parts)
  sharpness   the tile is as sharp as the photo's sharpest parts
  lighting    no shadow or light gradient left inside the tile
  distortion  how far the photo was from flat, and whether that could be undone
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from . import geometry
from .common import feature, fit, WORK


@dataclass
class Check:
    id: str
    status: str  # pass | warn | fail
    value: float | None
    limit: str
    critical: bool
    message: str

    def dict(self) -> dict:
        return asdict(self)


def _grade(value: float, good: float, ok: float, higher_is_better: bool = True) -> str:
    if higher_is_better:
        return "pass" if value >= good else "warn" if value >= ok else "fail"
    return "pass" if value <= good else "warn" if value <= ok else "fail"


def _lab(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)


def pattern_check(img: np.ndarray, window: tuple[int, int, int, int], period: tuple[int | None, int | None], tile: np.ndarray, periodic: bool, incomplete: bool = False) -> Check:
    if incomplete:
        return Check("pattern", "fail", None, "one full repeat each way", True,
                     "The pattern's repeat is larger than the marked area, so it cannot be made to repeat without inventing part of it. Mark a larger area or use a photo with at least one full repeat each way.")
    if periodic:
        # The pattern's detail (fades and wear removed), compared with the photo's neighbouring repeats, each allowed a
        # small alignment search; judged on the better-matching half (worn repeats differ, the tile came from a good one).
        x, y, w, h = window
        px, py = period
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        detail = gray - cv2.GaussianBlur(gray, (0, 0), max(2.0, 0.5 * max(px or 0, py or 0)))
        ref = detail[y : y + h, x : x + w]
        m = max(2, int(0.04 * max(px or 0, py or 0)))
        scores = []
        for k in (-2, -1, 1, 2):
            for dx, dy in ((k * (px or 0), 0), (0, k * (py or 0))):
                if not dx and not dy:
                    continue
                xx, yy = x + dx - m, y + dy - m
                if 0 <= xx and 0 <= yy and xx + w + 2 * m <= gray.shape[1] and yy + h + 2 * m <= gray.shape[0]:
                    res = cv2.matchTemplate(detail[yy : yy + h + 2 * m, xx : xx + w + 2 * m], ref, cv2.TM_CCOEFF_NORMED)
                    scores.append(float(res.max()))
        if not scores:
            return Check("pattern", "warn", None, "repeats match ≥ 0.6", True, "Only one repeat fits in the photo, so the repeat could not be confirmed. Mark a larger area.")
        scores.sort(reverse=True)
        v = float(np.median(scores[: max(1, (len(scores) + 1) // 2)]))
        status = _grade(v, 0.6, 0.4)
        msg = {"pass": "The tile matches the photo's other repeats.", "warn": "The photo's repeats differ somewhat (wear, folds or lighting).",
               "fail": "The tile does not match the photo's other repeats: the repeat or the correction is wrong."}[status]
        return Check("pattern", status, v, "repeats match ≥ 0.6", True, msg)
    src, til = _lab(img), _lab(tile)
    d_e = float(np.linalg.norm(np.median(src.reshape(-1, 3), 0) - np.median(til.reshape(-1, 3), 0)))
    std_ratio = float(til[..., 0].std() / (src[..., 0].std() + 1e-3))
    spec = _spectrum_similarity(img, tile)
    x, y, w, h = window
    from .analysis import evenness
    even = evenness(img[y : y + h, x : x + w])
    if even < 0.45:
        return Check("pattern", "fail", even, "an even, flat material", True,
                     "The area holds more than a flat material (folds, seams, objects or strong wear). Mark a flat, even part of the material.")
    bad = d_e > 6 or not 0.6 <= std_ratio <= 1.6 or spec < 0.85
    warn = d_e > 3 or not 0.8 <= std_ratio <= 1.25 or spec < 0.95
    status = "fail" if bad else "warn" if warn else "pass"
    msg = {"pass": "The tile has the photo's colours and grain.", "warn": "The tile differs a little from the rest of the photo.",
           "fail": "The tile does not look like the rest of the photo: the material is uneven or the area includes something else."}[status]
    return Check("pattern", status, spec, "spectrum ≥ 0.95, ΔE ≤ 3", False, msg)


def _spectrum_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation of the radially averaged log power spectra (the grain's scale and strength)."""
    def radial(img: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(fit(img, 256), cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = cv2.resize(g, (256, 256))
        g -= g.mean()
        p = np.abs(np.fft.fftshift(np.fft.fft2(g * cv2.createHanningWindow((256, 256), cv2.CV_32F)))) ** 2
        yy, xx = np.indices(p.shape)
        r = np.hypot(yy - 128, xx - 128).astype(int)
        prof = np.bincount(r.ravel(), np.log(p.ravel() + 1e-6)) / np.maximum(np.bincount(r.ravel()), 1)
        return prof[2:110]
    pa, pb = radial(a), radial(b)
    return float(np.corrcoef(pa, pb)[0, 1])


def geometry_check(img: np.ndarray, kind: str, period: tuple[int | None, int | None], lattice: tuple[np.ndarray, np.ndarray] | None) -> Check:
    """Re-measured on the corrected image: stripes still bent or unevenly spaced, lattice nodes still displaced."""
    if kind not in ("stripes", "lattice") or (period[0] is None and period[1] is None and lattice is None):
        return Check("geometry", "pass", None, "not measurable", False, "No repeat to measure straightness on (this material does not need it).")
    small = fit(img, WORK)
    s = small.shape[1] / img.shape[1]
    f = feature(small, max(small.shape[:2]) / 10)
    if lattice is not None and period[0] and period[1]:
        t = geometry.track_lattice(f, lattice[0] * s, lattice[1] * s)
        nodes = t["nodes"]
        if len(nodes) < 6:
            return Check("geometry", "warn", None, "nodes within 6% of a repeat", True, "Too few repeats to re-check the correction.")
        keys = np.array(list(nodes.keys()))
        pos = np.array([nodes[tuple(k)][0] for k in keys])
        good = np.array([nodes[tuple(k)][1] for k in keys]) >= 0.45
        if good.sum() < 4:
            return Check("geometry", "fail", None, "nodes within 6% of a repeat", True, "After correction the pattern's repeats still do not line up.")
        A = np.column_stack([np.ones(good.sum()), keys[good, 0], keys[good, 1]])
        sol, *_ = np.linalg.lstsq(A, pos[good], rcond=None)
        res = np.linalg.norm(pos[good] - A @ sol, axis=1)
        v = float(np.percentile(res, 90) / (min(np.linalg.norm(sol[1]), np.linalg.norm(sol[2])) + 1e-6))
        status = _grade(v, 0.06, 0.15, higher_is_better=False)
        return Check("geometry", status, v, "nodes within 6% of a repeat", True,
                     {"pass": "The repeats line up across the whole tile area.", "warn": "The repeats drift slightly across the photo.", "fail": "The repeats still drift across the photo after correction."}[status])
    p = period[0] or period[1]
    work = f if period[0] else f.T
    t = geometry.track_stripes(work, p * s)
    if not t.get("ok"):
        return Check("geometry", "warn", None, "straight within 8% of a repeat", True, "The stripes could not be re-measured.")
    X, S = t["X"], t["S"]
    good = S >= 0.3
    if good.mean() < 0.5:
        return Check("geometry", "fail", float(good.mean()), "straight within 8% of a repeat", True, "After correction the stripes cannot be followed: the photo is too distorted.")
    Xg = np.where(good, X, np.nan)
    bend = float(np.nanmax(np.nanmax(Xg, 0) - np.nanmin(Xg, 0)) / (p * s))
    spacing = np.diff(Xg, axis=1)
    cv = float(np.nanstd(spacing) / (np.nanmean(spacing) + 1e-6))
    v = max(bend, cv)
    status = _grade(v, 0.08, 0.2, higher_is_better=False)
    return Check("geometry", status, v, "straight within 8% of a repeat", True,
                 {"pass": "The stripes are straight and evenly spaced.", "warn": "The stripes are nearly straight; a slight bend or uneven spacing remains.", "fail": "The stripes are still bent or unevenly spaced after correction."}[status])


def seam_check(tile: np.ndarray, seams: dict) -> Check:
    """Wrap jumps (colour and gradient, against the tile's own 90th-percentile jump), banding (a step in the average
    brightness of rows/columns at the wrap: the horizontal break), and the joins' own visibility."""
    lab = _lab(tile)
    worst = 0.0
    notes = []
    for axis, name in ((1, "across"), (0, "down")):
        f = lab if axis == 1 else lab.transpose(1, 0, 2)
        j = ((np.roll(f, -1, axis=1) - f) ** 2).sum(2).mean(0)  # jump after each column, the last one is the wrap
        ratio = float(j[-1] / (np.percentile(j[:-1], 90) + 1e-3))
        m = f[..., 0].mean(0)
        steps = np.abs(np.diff(np.concatenate([m, m[:1]])))
        mad = float(np.median(np.abs(steps[:-1] - np.median(steps[:-1])))) * 1.4826 + float(np.median(steps[:-1])) + 0.05
        band = float(steps[-1] / mad)
        join = float(seams.get("x" if axis == 1 else "y", {}).get("error", 1.0))
        score = max(ratio / 1.4, band / 4, join / 1.0)
        worst = max(worst, score)
        if score > 1:
            notes.append(f"{name}: wrap {ratio:.1f}, step {band:.1f}, join {join:.1f}")
    status = "pass" if worst <= 1 else "warn" if worst <= 1.8 else "fail"
    msg = {"pass": "Opposite edges meet without a visible seam, both ways.", "warn": "A faint seam may show where the tile repeats.", "fail": "A visible seam or break where the tile repeats."}[status]
    return Check("seams", status, worst, "≤ 1 (wrap ≤ 90th pct jump, no brightness step)", True, msg + (f" ({'; '.join(notes)})" if notes else ""))


def colour_check(tile: np.ndarray, source: np.ndarray, usable: float) -> Check:
    """Chroma (a*, b*) of the tile against the photo's own region (before light correction, which changes only
    brightness). Lost colour in shadow or glare is reported."""
    a, b = _lab(tile).reshape(-1, 3), _lab(source).reshape(-1, 3)
    d = float(np.linalg.norm(np.median(a[:, 1:], 0) - np.median(b[:, 1:], 0)))
    status = _grade(d, 4, 8, higher_is_better=False)
    if usable < 0.85 and status == "pass":
        status = "warn"
    msg = {"pass": "Colours match the photographed material.", "warn": "Colours may differ slightly from the material.", "fail": "Colours differ from the photographed material."}[status]
    if usable < 0.85:
        msg += " Parts of the photo were too dark or too bright to read their true colour."
    return Check("colour", "warn" if status == "fail" else status, d, "Δa*b* ≤ 4", False, msg)


def _sharpness(img: np.ndarray) -> float:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(cv2.Laplacian(g, cv2.CV_32F).var() / (g.var() + 25))


def sharpness_check(tile: np.ndarray, source: np.ndarray, blur_share: float) -> Check:
    h, w = source.shape[:2]
    n = 6
    blocks = [_sharpness(source[i * h // n : (i + 1) * h // n, j * w // n : (j + 1) * w // n]) for i in range(n) for j in range(n)]
    ref = float(np.percentile(blocks, 80)) + 1e-6
    v = _sharpness(tile) / ref
    status = _grade(v, 0.6, 0.35)
    msg = {"pass": "As sharp as the photo.", "warn": "Softer than the sharpest part of the photo.", "fail": "Blurred: fine detail was lost."}[status]
    if blur_share > 0.5:
        status = "warn" if status == "pass" else status
        msg += " Much of the photo is out of focus."
    return Check("sharpness", status, v, "≥ 0.6 of the photo's sharpest parts", status == "fail", msg)


def lighting_check(lit: np.ndarray, window: tuple[int, int, int, int], period: tuple[int | None, int | None], kind: str) -> Check:
    """Light left in the source region of the corrected photo: brightness averaged over whole repeats (so the design
    cancels out), along lines or over stochastic grain locally; a print's axis without a known repeat is not judged
    (its variation is the design). Only the smooth trend counts (a 2nd-order surface), as a share of the mean."""
    x, y, w, h = window
    L = _lab(lit[y : y + h, x : x + w])[..., 0]
    px, py = period
    local = kind in ("stripes", "directional", "uniform", "irregular")
    kx = px or (max(9, w // 6) if local else w)
    ky = py or (max(9, h // 6) if local else h)
    kx, ky = int(min(kx, w)), int(min(ky, h))
    R = cv2.boxFilter(L, -1, (kx, ky), borderType=cv2.BORDER_REFLECT)
    R = R[ky // 2 : max(ky // 2 + 1, h - ky // 2), kx // 2 : max(kx // 2 + 1, w - kx // 2)]
    R = cv2.resize(R, (32, 32), interpolation=cv2.INTER_AREA) if min(R.shape) > 1 else R
    yy, xx = np.mgrid[0 : R.shape[0], 0 : R.shape[1]]
    xn, yn = xx / max(1, R.shape[1] - 1) * 2 - 1, yy / max(1, R.shape[0] - 1) * 2 - 1
    terms = np.stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn], -1).reshape(-1, 6)
    coef, *_ = np.linalg.lstsq(terms, R.reshape(-1), rcond=None)
    fitted = terms @ coef
    v = float((fitted.max() - fitted.min()) / (R.mean() + 1e-3))
    if px or py:
        # Averaged over exact repeats the design is gone: any band left (a sheen, a crease's shadow) is light.
        v = max(v, float((np.percentile(R, 97) - np.percentile(R, 3)) / (R.mean() + 1e-3)))
    status = _grade(v, 0.06, 0.12, higher_is_better=False)
    return Check("lighting", status, v, "brightness trend ≤ 6%", True,
                 {"pass": "Evenly lit: no shadow left in the tile.", "warn": "A slight light gradient remains in the tile.", "fail": "A shadow or light gradient remains in the tile: it would show as bands when repeated."}[status])


def distortion_check(warp_ok: bool, reason: str | None, metrics: dict, kind: str) -> Check:
    if kind not in ("stripes", "lattice"):
        return Check("distortion", "pass", None, "not measurable", False, "No repeat to measure distortion on.")
    if not warp_ok:
        return Check("distortion", "fail", None, "trackable", True, reason or "The photo is too distorted to correct. Take a flatter photo.")
    if metrics.get("measured") is False:
        return Check("distortion", "warn", None, "trackable", False, "Too few repeats in the photo to measure distortion; nothing was corrected.")
    bend = float(metrics.get("bend_periods", metrics.get("displacement_repeats", 0.0)) or 0.0)
    ratio = float(metrics.get("spacing_ratio", 1.0) or 1.0)
    share = float(metrics.get("tracked_share", 1.0) or 1.0)
    v = max(bend, ratio - 1)
    status = "pass" if v <= 0.35 and share >= 0.7 else "warn"
    msg = "The photo was nearly flat." if status == "pass" else "The photo was curved or uneven; it was straightened. Check the result."
    return Check("distortion", status, v, "bend ≤ 0.35 repeats", True, msg)


def aspect_check(out: np.ndarray, expected: float) -> Check:
    got = out.shape[1] / out.shape[0]
    v = abs(got / expected - 1)
    status = _grade(v, 0.02, 0.05, higher_is_better=False)
    return Check("aspect", status, v, "within 2% of the region", True, {"pass": "Proportions kept.", "warn": "Proportions differ slightly from the marked region.", "fail": "Proportions differ from the marked region."}[status])


def blocked(checks: list[Check]) -> bool:
    return any(c.critical and c.status == "fail" for c in checks)
