"""The standard (OpenCV) texture extraction: stages in order, each recorded with a picture and its numbers.

  region → perspective → classification → alignment (turn) → distortion correction → light → source region and tile
  → seamless joins → quality checks → relief maps

Single-image mode stops after light: no repeat search, no cutting, no joins; the whole region keeps its proportions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from . import analysis, geometry, illumination, quality, region, synthesis
from .common import WORK, Stage, TextureError, Trace, decode, feature, fit, thumb

VERSION = "standard-2"
Mode = Literal["tile", "single"]


@dataclass
class Result:
    color: np.ndarray
    normal: np.ndarray | None
    roughness: np.ndarray | None
    mode: str
    pattern: dict
    checks: list[quality.Check]
    quad: list[list[float]]
    auto_quad: bool
    turn: float
    design_angle: float  # degrees the pattern was turned to line it up; the material's own angle (3D turns it back)
    period: tuple[int | None, int | None]
    repeats: tuple[int, int]
    overlay: list[list[list[float]]] = field(default_factory=list)
    stages: list[Stage] = field(default_factory=list)
    rectified: np.ndarray | None = None

    @property
    def blocked(self) -> bool:
        return quality.blocked(self.checks)

    @property
    def reasons(self) -> list[str]:
        return [c.message for c in self.checks if c.status == "fail" or (c.status == "warn" and c.critical)]


def _draw_quad(photo: np.ndarray, quad: np.ndarray) -> np.ndarray:
    out = photo.copy()
    cv2.polylines(out, [quad.astype(np.int32).reshape(-1, 1, 2)], True, (11, 158, 245), max(2, photo.shape[1] // 300))
    return out


def _draw_lines(img: np.ndarray, lines: list[np.ndarray], scale: float, transposed: bool) -> np.ndarray:
    out = img.copy()
    for ln in lines:
        pts = ln / scale
        if transposed:
            pts = pts[:, ::-1]
        cv2.polylines(out, [pts.astype(np.int32).reshape(-1, 1, 2)], False, (11, 158, 245), max(1, img.shape[1] // 400))
    return out


def _surface(tile: np.ndarray, across: int = 4) -> np.ndarray:
    """The tile repeated over a surface at its own proportions (never stretched)."""
    h, w = tile.shape[:2]
    down = max(2, round(across * 0.75 * w / h))
    return np.tile(tile, (min(down, 12), across, 1))


def _seam_view(tile: np.ndarray) -> np.ndarray:
    big = np.tile(tile, (2, 2, 1))
    h, w = tile.shape[:2]
    out = big.copy()
    cv2.line(out, (w, 0), (w, 2 * h), (11, 158, 245), 1)
    cv2.line(out, (0, h), (2 * w, h), (11, 158, 245), 1)
    return out


def run(
    data: bytes | np.ndarray,
    mode: Mode = "tile",
    quad: list[list[float]] | None = None,
    pattern: str | None = None,
    direction: str | None = None,
    rotate: float | None = None,
    repeat: list[float] | None = None,
    light: bool = True,
    glare: bool = True,
    maps: bool = True,
    images: bool = False,
) -> Result:
    photo = data if isinstance(data, np.ndarray) else decode(data)
    ph, pw = photo.shape[:2]
    trace = Trace(images)
    corners, auto, edges = region.locate(photo, quad)
    H, rw, rh = region.homography(corners, (pw, ph))
    rect = cv2.warpPerspective(photo, H, (rw, rh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    trace.add("region", "Material region", _draw_quad(photo, corners) if images else None, found_automatically=auto, edges_known=edges, size=[rw, rh])
    quad_out = [[float(x / (pw - 1)), float(y / (ph - 1))] for x, y in corners]

    if mode == "single":
        return _single(photo, rect, H, corners, quad_out, auto, rotate, light, glare, maps, trace)

    # ---- classification
    small = fit(rect, WORK)
    pat, _ = analysis.classify(small, pattern if pattern in analysis.KINDS else None)
    sw, sh = small.shape[1], small.shape[0]
    if repeat and len(repeat) == 4:
        # The person marked one repeat (on the straightened photo): it seeds the lattice, no detection.
        rx_, ry_, rw_, rh_ = (float(v) for v in repeat)
        if rh_ >= 0.9:
            pat.kind, pat.angle, pat.lattice = "stripes", 90.0, analysis.Lattice(np.array([rw_ * sw, 0.0]), None, 1.0)
        elif rw_ >= 0.9:
            pat.kind, pat.angle, pat.lattice = "stripes", 0.0, analysis.Lattice(np.array([0.0, rh_ * sh]), None, 1.0)
        else:
            pat.kind, pat.lattice = "lattice", analysis.Lattice(np.array([rw_ * sw, 0.0]), np.array([0.0, rh_ * sh]), 1.0)
        pat.auto = False
    if direction in ("vertical", "horizontal") and pat.kind in ("stripes", "directional"):
        pat.angle = 90.0 if direction == "vertical" else 0.0
    trace.add("pattern", "Pattern found", None, kind=pat.kind, automatic=pat.auto, confidence=pat.confidence, angle=pat.angle,
              coherence=pat.coherence, feature_size=pat.corr_length, windows=[f"{w['window']}: {w['kind']}" for w in pat.windows])

    # ---- alignment: one turn, folded into the perspective warp
    if rotate is not None:
        deg = float(rotate)
    elif pat.kind in ("stripes", "directional"):
        target = (90.0 if pat.angle > 0 else -90.0) if abs(pat.angle) > 45 else 0.0
        deg = pat.angle - target
    elif pat.kind == "lattice" and pat.lattice is not None and pat.lattice.b is not None and not repeat:
        deg = -analysis.lattice_turn(pat.lattice, (0.45 * sw, 0.45 * sh))
    else:
        deg = 0.0
    if abs(deg) < 0.3:
        deg = 0.0
    design = 0.0 if rotate is not None else deg if (edges and abs(deg) >= 3) or abs(deg) > 15 else 0.0
    T, aw, ah = geometry.turn_matrix(rw, rh, deg)
    M = T @ H
    aligned = cv2.warpPerspective(photo, M, (aw, ah), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) if deg else rect
    trace.add("aligned", "Straightened", aligned if images else None, turn_degrees=deg, design_angle=design)

    # ---- distortion: stripes / one-way repeats are tracked as stripes; full lattices node by node
    small2 = fit(aligned, WORK)
    s2 = small2.shape[1] / aligned.shape[1]
    lat_out = None
    transposed = False
    one_way = pat.kind == "stripes" or (pat.kind == "lattice" and pat.lattice is not None and pat.lattice.b is None)
    warp: geometry.Warp | None = None
    work = aligned
    if one_way:
        along_y = (pat.kind == "stripes" and abs(pat.angle - deg) < 45) or (pat.kind == "lattice" and abs(pat.lattice.a[1]) > abs(pat.lattice.a[0]))
        if along_y:  # the repeat runs down the image: work transposed, so it runs across
            work, small2 = np.ascontiguousarray(aligned.transpose(1, 0, 2)), np.ascontiguousarray(small2.transpose(1, 0, 2))
            transposed = True
        f2 = feature(small2, max(small2.shape[:2]) / 10)
        ac = analysis.autocorr(f2)
        per, _ = analysis.fundamental(analysis.profile(ac, 0, int(f2.shape[1] * 0.45)))
        if per is not None:
            per = float(analysis.super_period(ac, np.array([per, 0.0]), 0.45 * f2.shape[1])[0])
        if per is None and pat.lattice is not None:
            per = float(np.linalg.norm(pat.lattice.a))
        if per is None:
            raise TextureError("No repeat could be measured. Choose another pattern type or mark one repeat.")
        warp = geometry.dewarp_stripes(work, f2, per, 1 / s2)
        if not warp.ok:
            warp.period = (max(4, round(per / s2)), None)
    elif pat.kind == "lattice" and pat.lattice is not None:
        f2 = feature(small2, max(small2.shape[:2]) / 10)
        lat2 = analysis.lattice(analysis.autocorr(f2)) if not repeat else None
        if lat2 is None:
            t = np.radians(-deg)
            rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            lat2 = analysis.Lattice(rot @ pat.lattice.a * small2.shape[1] / sw, rot @ pat.lattice.b * small2.shape[1] / sw, pat.lattice.strength)
        warp = geometry.dewarp_lattice(work, f2, lat2.a, lat2.b, 1 / s2)
        a_o, b_o = warp.lattice if warp.lattice else (lat2.a / s2, lat2.b / s2)
        lat_out = (a_o, b_o)
        tile = analysis.rect_tile(a_o, b_o, (0.8 * warp.image.shape[1], 0.8 * warp.image.shape[0]))
        if tile:
            tx, ty = tile
            fx, fy = max(4, round(tx)) / tx, max(4, round(ty)) / ty
            img_ = warp.image
            warp.image = cv2.resize(img_, (round(img_.shape[1] * fx), round(img_.shape[0] * fy)), interpolation=cv2.INTER_CUBIC)
            warp.period = (max(4, round(tx)), max(4, round(ty)))
            lat_out = (a_o * [fx, fy], b_o * [fx, fy])
        else:
            warp.metrics["repeat"] = "larger than the photo allows"
    img = warp.image if warp is not None else work
    period = warp.period if warp is not None else (None, None)
    trace.add("geometry", "Distortion corrected", _draw_lines(work, warp.lines, s2, False) if images and warp is not None and warp.lines else (img if images else None),
              **(warp.metrics if warp is not None else {}), corrected=bool(warp and warp.ok), period=list(period))

    # ---- light
    contrast = None
    if light and (period[0] or period[1]):
        lit, gain, contrast = illumination.normalize_periodic(img, period, along_lines=pat.kind != "lattice")
        illum = 1 / gain
    elif light:
        illum = illumination.estimate(img, pat.kind, period)
        lit, gain = illumination.correct(img, illum)
    else:
        illum, lit, gain = None, img, np.ones(img.shape[:2], np.float32)
    defects = illumination.defects(img, gain)
    if glare:
        lit = illumination.fill_specks(lit, defects["glare"])
    if images and illum is not None:
        trace.add("illumination", "Light in the photo", illum, gain_min=float(gain.min()), gain_max=float(gain.max()))
    trace.add("lit", "Evenly lit", lit if images else None, shadow=float(defects["shadow"].mean()), glare=float(defects["glare"].mean()), blur=float(defects["blur"].mean()))

    # ---- tile
    q = synthesis.quality_map(defects, gain, contrast, synthesis.consistency(lit, period))
    try:
        c = synthesis.cut(lit, pat.kind, period, q)
    except ValueError as exc:
        raise TextureError(str(exc)) from exc
    x, y, ww, wh = c.window
    if images:
        src = lit.copy()
        cv2.rectangle(src, (x, y), (x + ww, y + wh), (11, 158, 245), max(2, src.shape[1] // 300))
        trace.add("source", "Source region", src, window=list(c.window))
    usable = 1 - float((defects["shadow"][y : y + wh, x : x + ww] | defects["glare"][y : y + wh, x : x + ww]).mean())
    checks = [
        quality.pattern_check(lit, c.window, period, c.tile, periodic=bool(period[0] or period[1]),
                              incomplete=pat.kind == "lattice" and not (period[0] and period[1])),
        quality.geometry_check(img, pat.kind, period, lat_out),
        quality.seam_check(c.tile, c.seams),
        quality.colour_check(c.tile, img[y : y + wh, x : x + ww], usable),
        quality.sharpness_check(c.tile, img, float(defects["blur"].mean())),
        quality.lighting_check(lit, c.window, period, pat.kind),
        quality.distortion_check(warp.ok if warp else True, warp.reason if warp else None, warp.metrics if warp else {}, pat.kind),
    ]
    tile, per_out, reps = c.tile, c.period, c.repeats
    if transposed:
        tile = np.ascontiguousarray(tile.transpose(1, 0, 2))
        per_out, reps = (per_out[1], per_out[0]), (reps[1], reps[0])
    tile = fit(tile, 2048)
    if images:
        trace.add("tile", "Tile", tile, size=[tile.shape[1], tile.shape[0]], repeats=list(reps))
        trace.add("seams", "Seams (2×2)", _seam_view(tile), **{k: v["error"] for k, v in c.seams.items()})
        trace.add("surface", "Surface", fit(_surface(tile), 1400))
    normal = rough = None
    if maps:
        normal, rough = synthesis.surface_maps(tile, wraps=True)
    # Tracked lines back onto the photo (for the Studio's overlay).
    overlay = []
    if warp is not None and warp.lines:
        Minv = np.linalg.inv(M)
        for ln in warp.lines[:80]:
            pts = ln / s2
            if transposed:
                pts = pts[:, ::-1]
            back = cv2.perspectiveTransform(pts.reshape(1, -1, 2).astype(np.float64), Minv)[0]
            overlay.append([[float(px / (pw - 1)), float(py / (ph - 1))] for px, py in back])
    return Result(tile, normal, rough, "tile", _pattern_dict(pat), checks, quad_out, auto, deg, design, per_out, reps, overlay, trace.stages, aligned)


def _pattern_dict(pat: analysis.Pattern) -> dict:
    return {"kind": pat.kind, "automatic": pat.auto, "confidence": round(pat.confidence, 3), "angle": round(pat.angle, 2), "coherence": round(pat.coherence, 3)}


def _single(photo, rect, H, corners, quad_out, auto, rotate, light, glare, maps, trace) -> Result:
    rh, rw = rect.shape[:2]
    deg = float(rotate or 0.0)
    out = rect
    if deg:
        T, aw, ah = geometry.turn_matrix(rw, rh, deg)
        out = cv2.warpPerspective(photo, T @ H, (aw, ah), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    base = out
    gain = np.ones(out.shape[:2], np.float32)
    if light:
        illum = illumination.estimate(out, "single", (None, None))
        out, gain = illumination.correct(out, illum, strength=0.8)
        trace.add("illumination", "Light in the photo", illum if trace.images else None, gain_min=float(gain.min()), gain_max=float(gain.max()))
    defects = illumination.defects(base, gain)
    if glare:
        out = illumination.fill_specks(out, defects["glare"])
    usable = 1 - float((defects["shadow"] | defects["glare"]).mean())
    expected = base.shape[1] / base.shape[0]
    lighting = quality.lighting_check(out, (0, 0, out.shape[1], out.shape[0]), (None, None), "irregular")
    lighting.critical = False  # a picture's own light and dark areas are its design: noted, never a failure
    if lighting.status == "fail":
        lighting.status = "warn"
        lighting.message = "Light and dark areas remain; in a picture they may be part of the design."
    checks = [
        quality.sharpness_check(out, base, float(defects["blur"].mean())),
        lighting,
        quality.colour_check(out, base, usable),
        quality.aspect_check(out, expected),
    ]
    out = fit(out, 2048)
    trace.add("tile", "Image", out if trace.images else None, size=[out.shape[1], out.shape[0]])
    normal = rough = None
    if maps:
        normal, rough = synthesis.surface_maps(out, wraps=False)
    pattern = {"kind": "single", "automatic": False, "confidence": 1.0, "angle": 0.0, "coherence": 0.0}
    return Result(out, normal, rough, "single", pattern, checks, quad_out, auto, deg, 0.0, (None, None), (1, 1), [], trace.stages, rect)


def thumbnails(result: Result, side: int = 480) -> list[tuple[Stage, np.ndarray | None]]:
    return [(s, thumb(s.image, side) if s.image is not None else None) for s in result.stages]
