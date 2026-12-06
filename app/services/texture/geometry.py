"""Stage 3: geometric correction beyond the perspective warp.

1. A global turn that lines the pattern up with the image axes (stripes, grain, the lattice's smallest repeating
   rectangle), folded into the same single warp as the perspective correction.
2. For stripes: each stripe is tracked down the photo (band profiles matched against one period, the matched-filter
   way), its path smoothed to a low-order curve (a camera or a fold bends smoothly; a wavy stripe design is finer and
   is kept), and the photo is remapped so every stripe is straight and evenly spaced.
3. For lattices: the repeat's nodes are tracked across the photo (template matching from the centre outwards),
   their displacement from an ideal lattice is smoothed, and the photo is remapped onto that ideal lattice.
Where tracking fails, only the largest reliable block is kept (a flat region), and the distortion is reported.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .common import inscribed


@dataclass
class Warp:
    image: np.ndarray  # corrected full-size image
    period: tuple[int | None, int | None]  # exact repeat in output pixels (x, y), None: no repeat that way
    lattice: tuple[np.ndarray, np.ndarray] | None = None  # output-pixel lattice vectors (2D prints)
    metrics: dict = field(default_factory=dict)
    lines: list[np.ndarray] = field(default_factory=list)  # tracked stripes / lattice rows, in input pixels
    ok: bool = True
    reason: str | None = None


def turn_matrix(w: int, h: int, deg: float) -> tuple[np.ndarray, int, int]:
    """Turn a w×h image by `deg` (counter-clockwise as displayed) and keep the largest upright rectangle inside."""
    if abs(deg) < 1e-3:
        return np.eye(3), w, h
    cw, ch = inscribed(w, h, math.radians(deg))
    rot = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0), [0, 0, 1]])
    crop = np.array([[1, 0, -(w - cw) / 2], [0, 1, -(h - ch) / 2], [0, 0, 1]])
    return crop @ rot, max(16, int(cw)), max(16, int(ch))


# ---------------------------------------------------------------- stripes


def _ncc_rows(prof: np.ndarray, tmpl: np.ndarray) -> np.ndarray:
    """Normalised cross-correlation of a 1D template along each row of `prof` (bands × width)."""
    L = len(tmpl)
    t = (tmpl - tmpl.mean()) / (tmpl.std() + 1e-6)
    win = np.lib.stride_tricks.sliding_window_view(prof, L, axis=1)  # bands × positions × L
    mu = win.mean(-1, keepdims=True)
    sd = win.std(-1, keepdims=True) + 1e-6
    return (((win - mu) / sd) * t).mean(-1)


def _peak(row: np.ndarray, lo: float, hi: float) -> tuple[float, float]:
    a, b = max(0, int(math.floor(lo))), min(len(row) - 1, int(math.ceil(hi)))
    if b <= a:
        return float("nan"), -1.0
    i = a + int(np.argmax(row[a : b + 1]))
    v = float(row[i])
    if 0 < i < len(row) - 1:
        p, q, r = row[i - 1], row[i], row[i + 1]
        den = p - 2 * q + r
        return i + (0.5 * (p - r) / den if den else 0.0), v
    return float(i), v


def track_stripes(f: np.ndarray, period: float) -> dict:
    """Stripe positions down the image (stripes vertical): bands × stripes, with match scores."""
    h, w = f.shape
    P = float(period)
    nb = int(np.clip(h / max(P * 0.75, 10), 8, 40))
    edges = np.linspace(0, h, nb + 1).astype(int)
    prof = np.stack([f[edges[i] : edges[i + 1]].mean(0) for i in range(nb)])
    centres = (edges[:-1] + edges[1:]) / 2
    L = max(4, int(round(P)))
    if w < 3 * L:
        return {"ok": False}

    def periodicity(p: np.ndarray) -> float:
        a, b = p[:-L], p[L:]
        return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-6 and b.std() > 1e-6 else 0.0

    mid = range(nb // 5, max(nb // 5 + 1, 4 * nb // 5))
    ref = max(mid, key=lambda i: periodicity(prof[i]))
    x0 = w // 2 - L // 2
    ncc = _ncc_rows(prof, prof[ref, x0 : x0 + L])  # match of one period at each x (its left edge)
    # The stripes in the reference band: walk out from the template's own place, one period at a time.
    xs = [float(x0)]
    for step in (1, -1):
        x = float(x0)
        while True:
            nxt, v = _peak(ncc[ref], x + step * 0.7 * P if step > 0 else x - 1.3 * P, x + 1.3 * P if step > 0 else x - 0.7 * P)
            if math.isnan(nxt) or v < 0.2 or not (0 <= nxt <= ncc.shape[1] - 1):
                break
            xs.append(nxt)
            x = nxt
    xs = sorted(xs)
    K = len(xs)
    X = np.full((nb, K), np.nan)
    S = np.zeros((nb, K))
    X[ref] = xs
    S[ref] = [float(ncc[ref, int(round(x))]) for x in xs]
    for order_ in (range(ref + 1, nb), range(ref - 1, -1, -1)):
        prev = ref
        for b in order_:
            for k in range(K):
                guess = X[prev, k]
                if math.isnan(guess):
                    continue
                if guess - 0.3 * P < 0 or guess + 0.3 * P > ncc.shape[1] - 1:
                    X[b, k], S[b, k] = guess, 0.0  # the stripe leaves the image here: lost, not clamped to the edge
                    continue
                x, v = _peak(ncc[b], guess - 0.3 * P, guess + 0.3 * P)
                if v >= 0.25 and (k == 0 or math.isnan(X[b, k - 1]) or x > X[b, k - 1] + 0.4 * P):
                    X[b, k], S[b, k] = x, v
                else:
                    X[b, k], S[b, k] = guess, 0.0  # carried: the next band searches from here
            prev = b
    return {"ok": K >= 3, "X": X, "S": S, "y": centres, "P": P, "L": L, "bands": nb}


def _runs(valid: np.ndarray) -> tuple[int, int]:
    """Longest run of True: (start, end exclusive)."""
    best, start = (0, 0), None
    for i, v in enumerate(list(valid) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def dewarp_stripes(img: np.ndarray, f: np.ndarray, period: float, scale: float) -> Warp:
    """Straight, evenly spaced vertical stripes. `f` is the analysis-size feature, `scale` full/analysis."""
    t = track_stripes(f, period)
    if not t.get("ok"):
        return Warp(img, (None, None), ok=False, reason="Too few stripes to measure: mark a wider area.")
    X, S, yc, P, L = t["X"], t["S"], t["y"], t["P"], t["L"]
    good = S >= 0.3
    # The reliable block: bands where most stripes were matched, stripes matched in most of those bands.
    band_ok = good.mean(1) >= 0.6
    b0, b1 = _runs(band_ok)
    if b1 - b0 < max(3, 0.3 * len(yc)):
        return Warp(img, (None, None), ok=False, reason="The stripes could not be followed down the photo (folds or blur). Mark a flatter area or take a flatter photo.")
    k_ok = good[b0:b1].mean(0) >= 0.7
    k0, k1 = _runs(k_ok)
    # Every kept stripe must be matched in every kept band (a curve is never extrapolated into its neighbour): drop
    # the edge stripe with the fewest matches, or narrow the bands, until that holds.
    while k1 - k0 >= 3:
        full = good[:, k0:k1].all(1)
        c0, c1 = _runs(full)
        if c1 - c0 >= max(3, 0.5 * (b1 - b0)):
            b0, b1 = c0, c1
            break
        if good[b0:b1, k0].sum() <= good[b0:b1, k1 - 1].sum():
            k0 += 1
        else:
            k1 -= 1
    if k1 - k0 < 3:
        return Warp(img, (None, None), ok=False, reason="Too few stripes could be followed: mark a wider, flatter area.")
    # Each stripe's path: a smooth curve (cubic at most) through its matches, weighted by how well they matched.
    yy = (yc[b0:b1] - yc[b0:b1].mean()) / (np.ptp(yc[b0:b1]) / 2 + 1e-6)
    coeffs, resid = [], []
    for k in range(k0, k1):
        xk, wk = X[b0:b1, k], np.where(good[b0:b1, k], S[b0:b1, k], 0.0)
        deg = min(3, int((wk > 0).sum()) - 1)
        c = np.polyfit(yy, xk, deg, w=np.sqrt(wk + 1e-6))
        coeffs.append(c)
        resid.append(float(np.sqrt(np.average((np.polyval(c, yy) - xk) ** 2, weights=wk + 1e-6))))
    path = np.stack([np.polyval(c, yy) for c in coeffs], 1)  # bands × stripes, analysis px
    spacing = np.diff(path, axis=1)
    pitch = float(np.median(spacing))
    bend = float(np.max(np.ptp(path, axis=0)) / pitch)
    ratio = float(spacing.max() / max(spacing.min(), 1e-6))
    metrics = {
        "period_px": pitch * scale,
        "tracked_share": float(good.mean()),
        "kept_bands": f"{b1 - b0}/{len(yc)}",
        "kept_stripes": k1 - k0,
        "bend_periods": bend,
        "spacing_ratio": ratio,
        "path_residual": float(np.median(resid) / pitch),
    }
    if ratio > 2.5 or bend > 4:
        return Warp(img, (None, None), metrics=metrics, ok=False, reason="The fabric is folded or curved too strongly to straighten. Take a flatter photo.")
    # Full-size remap: output column u lies between stripes k and k+1 at the same fraction; rows interpolate the curves.
    H, W = img.shape[:2]
    Pf = max(4, int(round(pitch * scale)))
    U = np.arange(k1 - k0) * Pf
    out_w = int(U[-1])
    y_full = np.arange(H, dtype=np.float64)
    y_lo, y_hi = yc[b0] * scale, yc[b1 - 1] * scale
    y_sel = (y_full >= y_lo) & (y_full <= y_hi)
    y_out = y_full[y_sel]
    yn = (y_out / scale - yc[b0:b1].mean()) / (np.ptp(yc[b0:b1]) / 2 + 1e-6)
    rows = np.stack([np.polyval(c, yn) for c in coeffs], 1) * scale + (L * scale) / 2  # stripe positions at their centre
    u = np.arange(out_w, dtype=np.float64)
    map_x = np.stack([np.interp(u, U, r) for r in rows]).astype(np.float32)
    map_y = np.repeat(y_out[:, None], out_w, 1).astype(np.float32)
    out = cv2.remap(img, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    lines = [np.stack([path[:, i] + L / 2, yc[b0:b1]], 1) for i in range(path.shape[1])]
    metrics["kept_area"] = float(out.shape[0] * out.shape[1] / (H * W))
    return Warp(out, (Pf, None), metrics=metrics, lines=lines)


# ---------------------------------------------------------------- lattices


def track_lattice(f: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    """The repeat's nodes (i, j) → position and match score, from the centre outwards."""
    h, w = f.shape
    S = int(np.clip(1.1 * max(np.linalg.norm(a), np.linalg.norm(b)), 12, 0.45 * min(h, w)))
    R = 0.35 * min(np.linalg.norm(a), np.linalg.norm(b))
    half = S // 2
    c0 = np.array([w / 2, h / 2])
    src = f.astype(np.float32)
    tmpl = src[int(c0[1]) - half : int(c0[1]) - half + S, int(c0[0]) - half : int(c0[0]) - half + S]
    if tmpl.shape != (S, S):
        return {"nodes": {}}
    nodes: dict[tuple[int, int], tuple[np.ndarray, float]] = {(0, 0): (c0, 1.0)}
    queue = deque([(0, 0)])
    steps = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    while queue:
        i, j = queue.popleft()
        base, _ = nodes[(i, j)]
        for di, dj in steps:
            key = (i + di, j + dj)
            if key in nodes:
                continue
            pred = base + di * a + dj * b
            x0, y0 = int(round(pred[0] - half - R)), int(round(pred[1] - half - R))
            x1, y1 = x0 + S + int(2 * R), y0 + S + int(2 * R)
            if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
                continue
            res = cv2.matchTemplate(src[y0:y1, x0:x1], tmpl, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            pos = np.array([x0 + loc[0] + half, y0 + loc[1] + half], np.float64)
            if score < 0.3:
                pos = pred  # unreliable: keep the prediction, so the walk goes on
            nodes[key] = (pos, float(score))
            queue.append(key)
    return {"nodes": nodes, "size": S}


def dewarp_lattice(img: np.ndarray, f: np.ndarray, a: np.ndarray, b: np.ndarray, scale: float) -> Warp:
    t = track_lattice(f, a, b)
    nodes = t["nodes"]
    if len(nodes) < 9:
        # Too few repeats to measure the shape: nothing is corrected, and that is reported (not a failure).
        return Warp(img, (None, None), lattice=(a * scale, b * scale), metrics={"measured": False, "nodes": len(nodes)})
    keys = np.array(list(nodes.keys()))
    pos = np.array([nodes[tuple(k)][0] for k in keys])
    score = np.array([nodes[tuple(k)][1] for k in keys])
    good = score >= 0.45
    # The ideal lattice: least squares on the reliable central nodes.
    central = good & (np.abs(keys).max(1) <= 2)
    use = central if central.sum() >= 5 else good
    if use.sum() < 4:
        return Warp(img, (None, None), lattice=(a * scale, b * scale), ok=False, reason="The pattern's repeats do not match each other: mark a flat area of the material.")
    A = np.column_stack([np.ones(use.sum()), keys[use, 0], keys[use, 1]])
    sol, *_ = np.linalg.lstsq(A, pos[use], rcond=None)
    c, a2, b2 = sol[0], sol[1], sol[2]
    ideal = c + keys[:, :1] * a2 + keys[:, 1:] * b2
    disp = pos - ideal
    imin, jmin = keys.min(0)
    gw, gh = keys[:, 0].max() - imin + 1, keys[:, 1].max() - jmin + 1
    grid = np.zeros((gh, gw, 2), np.float32)
    weight = np.zeros((gh, gw), np.float32)
    for (i, j), d, g in zip(keys, disp, good):
        if g:
            grid[j - jmin, i - imin] = d
            weight[j - jmin, i - imin] = 1
    # Fill unreliable nodes from their neighbours, then smooth: a fold or curve moves the pattern smoothly.
    for _ in range(20):
        blur = cv2.blur(grid * weight[..., None], (3, 3))
        wb = cv2.blur(weight, (3, 3))
        fill = (weight == 0) & (wb > 0)
        grid[fill] = blur[fill] / wb[fill, None]
        weight[fill] = 1
    grid = cv2.GaussianBlur(grid, (0, 0), 0.8)
    norm = min(np.linalg.norm(a2), np.linalg.norm(b2))
    resid = float(np.median(np.linalg.norm(disp[good] - np.array([grid[j - jmin, i - imin] for i, j in keys[good]]), axis=1)) / norm)
    severity = float(np.abs(grid).max() / norm)
    metrics = {"tracked_share": float(good.mean()), "nodes": int(len(nodes)), "displacement_repeats": severity, "node_residual": resid}
    if good.mean() < 0.4:
        return Warp(img, (None, None), lattice=(a2 * scale, b2 * scale), metrics=metrics, ok=False,
                    reason="The pattern's repeats differ across the photo: its true repeat may be larger than the marked area, or the material is folded or curved. Mark a larger flat area, or mark one repeat yourself.")
    H, W = img.shape[:2]
    if severity > 0.08:
        # Remap: each output pixel's lattice coordinates pick the smoothed displacement.
        M = np.column_stack([a2, b2])
        Minv = np.linalg.inv(M)
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        px, py = xs / scale - c[0], ys / scale - c[1]
        gi = (Minv[0, 0] * px + Minv[0, 1] * py - imin).astype(np.float32)
        gj = (Minv[1, 0] * px + Minv[1, 1] * py - jmin).astype(np.float32)
        d = cv2.remap(grid, gi, gj, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        img = cv2.remap(img, xs + d[..., 0] * scale, ys + d[..., 1] * scale, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    rows = []
    for j in sorted({int(k[1]) for k in keys}):
        row = sorted((int(k[0]), nodes[(int(k[0]), j)][0]) for k in keys if k[1] == j)
        if len(row) >= 2:
            rows.append(np.array([p for _, p in row]))
    return Warp(img, (None, None), lattice=(a2 * scale, b2 * scale), metrics=metrics, lines=rows)
