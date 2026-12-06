"""Stage 2: what kind of pattern the material has, from its structure and its repeats.

Orientation comes from the structure tensor (direction and coherence of the local gradients), repeats from the 2D
autocorrelation (FFT, normalised by the overlap). Both are measured on the whole region and on overlapping windows
(local analysis), so a curved or folded photo still shows its pattern where it is flat enough, and the windows'
disagreement measures the distortion.

Kinds:
  stripes      one repeating direction, unchanged along the lines (vertical, horizontal or diagonal stripes)
  lattice      two independent repeats: geometric, floral, checks, staggered and half-drop prints
  directional  lines without a repeat: wood grain, natural fibres
  uniform      fine, even, structureless: plain cloth, leather, fine grain
  irregular    larger structure without a repeat: marble, stone
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .common import MIN_PERIOD, feature

KINDS = ("stripes", "lattice", "directional", "uniform", "irregular")


@dataclass
class Lattice:
    a: np.ndarray  # repeat vectors in analysis pixels (dx, dy); b is None for stripes
    b: np.ndarray | None
    strength: float  # autocorrelation at the repeat, 0..1


@dataclass
class Pattern:
    kind: str
    auto: bool
    confidence: float
    angle: float  # direction of the lines (stripes, grain) in degrees, 0 = horizontal, (-90, 90]
    coherence: float
    lattice: Lattice | None
    corr_length: float  # analysis px where the material stops resembling itself (feature size)
    windows: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------- orientation


def tensor(f: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    g = cv2.GaussianBlur(f, (0, 0), 1.0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.GaussianBlur(gx * gx, (0, 0), sigma), cv2.GaussianBlur(gy * gy, (0, 0), sigma), cv2.GaussianBlur(gx * gy, (0, 0), sigma)


def orientation(jxx: np.ndarray, jyy: np.ndarray, jxy: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float]:
    """Line direction in degrees (-90, 90] and coherence (0: no direction, 1: perfect lines) of the summed tensor."""
    sel = (slice(None),) if mask is None else mask
    xx, yy, xy = float(jxx[sel].sum()), float(jyy[sel].sum()), float(jxy[sel].sum())
    grad = 0.5 * math.degrees(math.atan2(2 * xy, xx - yy))  # the gradient's direction
    line = grad + 90
    line = line - 180 if line > 90 else line
    coh = math.sqrt((xx - yy) ** 2 + 4 * xy * xy) / (xx + yy + 1e-9)
    return line, coh


def orientation_field(f: np.ndarray, n: int = 8) -> list[dict]:
    """Block-wise line direction and coherence: where the pattern bends."""
    h, w = f.shape
    jxx, jyy, jxy = tensor(f, max(2.0, min(h, w) / 48))
    out = []
    for i in range(n):
        for j in range(n):
            m = np.zeros(f.shape, bool)
            m[i * h // n : (i + 1) * h // n, j * w // n : (j + 1) * w // n] = True
            ang, coh = orientation(jxx, jyy, jxy, m)
            out.append({"x": (j + 0.5) / n, "y": (i + 0.5) / n, "angle": ang, "coherence": coh})
    return out


# ---------------------------------------------------------------- repeats


def autocorr(f: np.ndarray) -> np.ndarray:
    """Normalised 2D autocorrelation, shifts up to half the size each way, zero shift at the centre."""
    h, w = f.shape
    f = f - f.mean()
    var = float((f * f).mean()) + 1e-9
    spec = np.fft.rfft2(f, s=(2 * h, 2 * w))
    ac = np.fft.fftshift(np.fft.irfft2(spec * np.conj(spec), s=(2 * h, 2 * w)))
    hy, hx = h // 2, w // 2
    ac = ac[h - hy : h + hy + 1, w - hx : w + hx + 1]
    dy = np.abs(np.arange(-hy, hy + 1))[:, None]
    dx = np.abs(np.arange(-hx, hx + 1))[None, :]
    return (ac / ((h - dy) * (w - dx) * var)).astype(np.float32)


def at(ac: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Autocorrelation at shift vectors (N×2, dx dy), bilinear."""
    pts = np.atleast_2d(np.asarray(pts, np.float32))
    cy, cx = ac.shape[0] // 2, ac.shape[1] // 2
    mx = (pts[:, 0] + cx).reshape(1, -1).astype(np.float32)
    my = (pts[:, 1] + cy).reshape(1, -1).astype(np.float32)
    return cv2.remap(ac, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0).ravel()


def profile(ac: np.ndarray, direction: float, length: int) -> np.ndarray:
    """Autocorrelation along a direction (degrees), shifts 0..length."""
    u = np.array([math.cos(math.radians(direction)), math.sin(math.radians(direction))])
    d = np.arange(length + 1, dtype=np.float32)
    return at(ac, d[:, None] * u[None, :])


def fundamental(r: np.ndarray, lo: int = MIN_PERIOD) -> tuple[float | None, float]:
    """The fundamental repeat in a 1D autocorrelation: the shortest strong, prominent peak (a harmonic is longer;
    a partial motif match is weaker than the full repeat). Sub-pixel. Returns (period, strength)."""
    hi = len(r) - 2
    if hi <= lo + 1:
        return None, 0.0
    floor = np.minimum.accumulate(r)
    cands = [d for d in range(lo, hi + 1) if r[d] > r[d - 1] and r[d] >= r[d + 1] and r[d] >= 0.25 and r[d] - floor[d] >= 0.18]
    if not cands:
        return None, 0.0
    best = max(r[d] for d in cands)
    d = next(d for d in cands if r[d] >= 0.8 * best)
    a, b, c = r[d - 1], r[d], r[d + 1]
    den = a - 2 * b + c
    return float(d + (0.5 * (a - c) / den if den != 0 else 0.0)), float(b)


def super_period(ac: np.ndarray, v: np.ndarray, reach: float) -> np.ndarray:
    """A short repeat that is only part of the pattern (a glen check's houndstooth inside its overcheck): if the
    correlation dips between multiples of `v` and comes back at a larger multiple, that multiple is the repeat."""
    n = float(np.linalg.norm(v))
    kmax = int(reach / max(n, 1e-6))
    if kmax < 3:
        return v
    r = at(ac, np.arange(1, kmax + 1, dtype=np.float32)[:, None] * np.asarray(v, np.float32)[None, :])
    for k in range(3, kmax + 1):
        rk = r[k - 1]
        if rk >= 0.3 and rk >= 0.9 * r[0] and r[1 : k - 1].min() < 0.85 * rk:
            return np.asarray(v) * k
    return np.asarray(v)


def _refine(ac: np.ndarray, v: np.ndarray) -> np.ndarray:
    cy, cx = ac.shape[0] // 2, ac.shape[1] // 2
    x, y = int(round(v[0] + cx)), int(round(v[1] + cy))
    if not (1 <= x < ac.shape[1] - 1 and 1 <= y < ac.shape[0] - 1):
        return v
    p = ac[y - 1 : y + 2, x - 1 : x + 2].astype(np.float64)
    dx = 0.5 * (p[1, 0] - p[1, 2]) / (p[1, 0] - 2 * p[1, 1] + p[1, 2] or 1e-9)
    dy = 0.5 * (p[0, 1] - p[2, 1]) / (p[0, 1] - 2 * p[1, 1] + p[2, 1] or 1e-9)
    return np.array([x - cx + np.clip(dx, -0.5, 0.5), y - cy + np.clip(dy, -0.5, 0.5)])


def lattice(ac: np.ndarray) -> Lattice | None:
    """Two independent repeat vectors from the autocorrelation's peaks (any lattice: square, rectangular, staggered,
    half-drop, diagonal), reduced to the shortest basis and checked against harmonics."""
    hy, hx = ac.shape[0] // 2, ac.shape[1] // 2
    k = 2 * MIN_PERIOD + 1
    peaks = (ac >= cv2.dilate(ac, np.ones((7, 7), np.uint8))) & (ac >= 0.3) & (ac - cv2.erode(ac, np.ones((k, k), np.uint8)) >= 0.15)
    ys, xs = np.nonzero(peaks)
    vecs = np.stack([xs - hx, ys - hy], 1).astype(np.float64)
    vals = ac[ys, xs]
    keep = (np.hypot(vecs[:, 0], vecs[:, 1]) >= MIN_PERIOD) & ((vecs[:, 1] > 0) | ((vecs[:, 1] == 0) & (vecs[:, 0] > 0)))
    vecs, vals = vecs[keep], vals[keep]
    if len(vecs) < 2:
        return None
    near = np.hypot(vecs[:, 0], vecs[:, 1]) <= 0.7 * min(hx, hy)
    if not near.any():
        return None
    vmax = float(vals[near].max())
    order_ = np.argsort(np.hypot(vecs[:, 0], vecs[:, 1]))
    a = next((vecs[i] for i in order_ if vals[i] >= 0.7 * vmax), None)
    if a is None:
        return None
    b = None
    for i in order_:
        v = vecs[i]
        cosang = abs(np.dot(a, v)) / (np.linalg.norm(a) * np.linalg.norm(v))
        if cosang < math.cos(math.radians(25)) and vals[i] >= 0.55 * vmax:
            b = v
            break
    if b is None:
        return None
    a, b = _refine(ac, a), _refine(ac, b)
    # Lagrange reduction: the shortest, most orthogonal basis of the same lattice.
    for _ in range(10):
        if np.linalg.norm(b) < np.linalg.norm(a):
            a, b = b, a
        m = round(float(np.dot(a, b) / np.dot(a, a)))
        if m == 0:
            break
        b = b - m * a
    # A harmonic: half the vector repeats just as well.
    for name in ("a", "b"):
        v = a if name == "a" else b
        if np.linalg.norm(v) / 2 >= MIN_PERIOD and at(ac, v / 2)[0] >= 0.8 * at(ac, v)[0]:
            v = v / 2
            a, b = (v, b) if name == "a" else (a, v)
    reach = 0.45 * min(hx, hy) * 2
    a, b = super_period(ac, a, reach), super_period(ac, b, reach)
    sa, sb = float(at(ac, a)[0]), float(at(ac, b)[0])
    sab = float(max(at(ac, a + b)[0], at(ac, a - b)[0]))
    if min(sa, sb) < 0.3 or sab < 0.2:
        return None
    return Lattice(a, b, min(sa, sb))


def corr_length(ac: np.ndarray) -> float:
    """Shift where the material, averaged over directions, stops resembling itself (correlation below 0.35)."""
    n = min(ac.shape) // 2
    for d in range(1, n):
        ring = at(ac, np.array([[d * math.cos(t), d * math.sin(t)] for t in np.linspace(0, math.pi, 16, endpoint=False)]))
        if ring.mean() < 0.35:
            return float(d)
    return float(n)


# ---------------------------------------------------------------- classification


def _window(f: np.ndarray) -> dict:
    h, w = f.shape
    jxx, jyy, jxy = tensor(f, max(2.0, min(h, w) / 48))
    angle, coh = orientation(jxx, jyy, jxy)
    ac = autocorr(f)
    reach = int(min(h, w) * 0.45)
    along = profile(ac, angle, reach)
    r_line = float(along[MIN_PERIOD : max(MIN_PERIOD + 2, reach // 2)].mean())
    period, p_strength = fundamental(profile(ac, angle + 90, reach))
    if period is not None:
        n = np.array([math.cos(math.radians(angle + 90)), math.sin(math.radians(angle + 90))])
        period = float(np.linalg.norm(super_period(ac, n * period, reach)))
    lat = lattice(ac) if r_line < 0.6 else None
    if lat is not None and lat.strength >= 0.35:
        kind, score = "lattice", lat.strength
    elif period is not None and p_strength >= 0.3 and (r_line >= 0.4 or coh >= 0.45):
        kind, score = "stripes", p_strength * max(r_line, coh)
    else:
        # A print that repeats one way only within the photo (its repeat the other way is wider than the photo):
        # a lattice known along one axis.
        axis = None
        for deg, span in ((0, w), (90, h)):
            per, strength = fundamental(profile(ac, deg, int(span * 0.45)))
            if per is not None and strength >= 0.5 and (axis is None or strength > axis[2]):
                axis = (deg, per, strength)
        if axis is not None:
            v = np.array([math.cos(math.radians(axis[0])), math.sin(math.radians(axis[0]))]) * axis[1]
            lat = Lattice(v, None, axis[2])
            kind, score = "lattice", 0.8 * axis[2]
        elif coh >= 0.55 or (coh >= 0.3 and r_line >= 0.35):  # real grain wanders: a strong direction is enough
            kind, score = "directional", min(1.0, coh + 0.2)
        else:
            kind, score = "stochastic", 0.25
    return {"kind": kind, "score": float(score), "angle": angle, "coherence": coh, "r_line": r_line, "period": period,
            "p_strength": p_strength, "lattice": lat, "ac": ac}


def classify(img: np.ndarray, hint: str | None = None) -> tuple[Pattern, np.ndarray]:
    """The pattern of a straight-on material image (analysis size). Returns it and the feature image."""
    f = feature(img, max(img.shape[:2]) / 10)
    h, w = f.shape
    crops = {
        "whole": f,
        "centre": f[h // 5 : 4 * h // 5, w // 5 : 4 * w // 5],
        "top-left": f[: 3 * h // 5, : 3 * w // 5],
        "top-right": f[: 3 * h // 5, 2 * w // 5 :],
        "bottom-left": f[2 * h // 5 :, : 3 * w // 5],
        "bottom-right": f[2 * h // 5 :, 2 * w // 5 :],
    }
    wins = {name: _window(c) for name, c in crops.items() if min(c.shape) >= 4 * MIN_PERIOD}
    votes: dict[str, float] = {}
    whole_repeats = wins["whole"]["kind"] in ("stripes", "lattice") and wins["whole"]["score"] >= 0.3
    for name, wi in wins.items():
        # A window too small to hold two repeats sees none: no evidence against the repeat the whole region shows.
        if whole_repeats and wi["kind"] == "stochastic":
            continue
        votes[wi["kind"]] = votes.get(wi["kind"], 0.0) + wi["score"] * (1.5 if name in ("whole", "centre") else 1.0)
    total = sum(votes.values()) or 1.0
    kind = max(votes, key=votes.get)
    confidence = votes[kind] / total
    whole = wins["whole"]
    cl = corr_length(whole["ac"])
    if kind == "stochastic":
        # Judged with the photo's light divided out: shading is not the material's structure.
        flat = _flatten(img)
        kind = "uniform" if evenness(flat) >= 0.6 and mid_structure(flat) < 0.06 else "irregular"
    auto = True
    if hint and hint in KINDS:
        auto, kind = False, hint
    # The measurements of the window that shows this kind best (the flattest part of a curved photo).
    best = max((wi for wi in wins.values() if wi["kind"] == kind or (kind in ("uniform", "irregular") and wi["kind"] == "stochastic")),
               key=lambda wi: wi["score"], default=whole)
    lat: Lattice | None = None
    angle, coh = best["angle"], best["coherence"]
    if kind == "lattice":
        full = [wi["lattice"] for wi in (best, whole) if wi["lattice"] is not None and wi["lattice"].b is not None]
        lat = full[0] if full else (best["lattice"] or whole["lattice"] or lattice(whole["ac"]))
        if lat is None:
            kind = "stripes" if whole["period"] else "irregular"
    if kind == "stripes":
        per = best["period"] or whole["period"]
        if per is None:
            # Forced to stripes but no repeat across the lines: measure across the whole region's direction.
            per, _ = fundamental(profile(whole["ac"], whole["angle"] + 90, int(min(h, w) * 0.45)))
        if per is None:
            kind = "directional"
        else:
            n = np.array([math.cos(math.radians(angle + 90)), math.sin(math.radians(angle + 90))])
            lat = Lattice(n * per, None, best["p_strength"] or whole["p_strength"])
    windows = [{"window": n, "kind": wi["kind"], "angle": wi["angle"], "coherence": wi["coherence"], "period": wi["period"]} for n, wi in wins.items()]
    return Pattern(kind, auto, float(confidence), float(angle), float(coh), lat, cl, windows), f


def evenness(img: np.ndarray) -> float:
    """1 when the material looks the same everywhere, lower when parts differ (large motifs, a scene, a fold): the
    spread of 4×4 block colours and contrasts."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    means, stds = [], []
    for i in range(4):
        for j in range(4):
            block = lab[i * h // 4 : (i + 1) * h // 4, j * w // 4 : (j + 1) * w // 4]
            means.append(block.reshape(-1, 3).mean(0))
            stds.append(block[..., 0].std())
    spread = float(np.linalg.norm(np.array(means) - np.mean(means, 0), axis=1).mean())
    stds_ = np.array(stds)
    cv = float(stds_.std() / (stds_.mean() + 1))
    return float(np.clip(1 - max(0.0, spread - 4) / 20 - max(0.0, cv - 0.25), 0, 1))


def _flatten(img: np.ndarray) -> np.ndarray:
    lin = img.astype(np.float32) + 1
    light = cv2.GaussianBlur(lin, (0, 0), max(img.shape[:2]) / 6)
    return np.clip(lin / light * light.mean((0, 1)), 0, 255).astype(np.uint8)


def mid_structure(img: np.ndarray) -> float:
    """Structure between the grain and the light (3 to 24 px, band-pass), relative to the brightness: plain cloth,
    leather, wood and stone stay low; flowers, motifs, folds and objects do not."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dog = cv2.GaussianBlur(g, (0, 0), 3) - cv2.GaussianBlur(g, (0, 0), 24)
    return float(dog.std() / (g.mean() + 1e-3))


def rect_tile(a: np.ndarray, b: np.ndarray, limit: tuple[float, float], tol: float = 0.04) -> tuple[float, float] | None:
    """The smallest upright rectangle that repeats on this lattice (a horizontal and a vertical lattice vector), if
    it fits `limit` (w, h). Staggered and half-drop prints give a rectangle of several motifs."""
    best_x = best_y = None
    for m in range(-6, 7):
        for n in range(-6, 7):
            if m == 0 and n == 0:
                continue
            v = m * a + n * b
            length = float(np.hypot(*v))
            if abs(v[1]) <= tol * length + 0.75 and v[0] > MIN_PERIOD and (best_x is None or v[0] < best_x):
                best_x = float(v[0])
            if abs(v[0]) <= tol * length + 0.75 and v[1] > MIN_PERIOD and (best_y is None or v[1] < best_y):
                best_y = float(v[1])
    if best_x is None or best_y is None or best_x > limit[0] or best_y > limit[1]:
        return None
    return best_x, best_y


def lattice_turn(lat: Lattice, limit: tuple[float, float]) -> float:
    """The turn (degrees) that lines the lattice up with the image axes with the smallest repeating rectangle;
    0 when it already lines up about as well."""
    def rot(v: np.ndarray, deg: float) -> np.ndarray:
        t = math.radians(deg)
        return np.array([v[0] * math.cos(t) - v[1] * math.sin(t), v[0] * math.sin(t) + v[1] * math.cos(t)])

    options: list[tuple[float, float]] = []
    seen = set()
    for m in range(-2, 3):
        for n in range(-2, 3):
            if (m, n) == (0, 0) or lat.b is None:
                continue
            v = m * lat.a + n * lat.b
            ang = math.degrees(math.atan2(v[1], v[0]))
            turn = -(((ang + 45) % 90) - 45)
            key = round(turn, 1)
            if key in seen:
                continue
            seen.add(key)
            tile = rect_tile(rot(lat.a, turn), rot(lat.b, turn), limit)
            if tile:
                options.append((tile[0] * tile[1] * (1 + abs(turn) / 90), turn))
    if not options:
        return 0.0
    straight = next((cost for cost, turn in options if abs(turn) < 1.0), None)
    cost, turn = min(options)
    return 0.0 if straight is not None and straight <= 1.2 * cost else turn
