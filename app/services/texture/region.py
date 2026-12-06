"""Stage 1: where the material is in the photo, and the perspective warp that makes it a straight-on rectangle at its
real proportions."""

from __future__ import annotations

import math

import cv2
import numpy as np

from .common import TextureError, order


def _largest_rect(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """The largest upright rectangle of True cells (x, y, w, h): the maximal-rectangle-in-a-histogram scan."""
    h, w = mask.shape
    heights = np.zeros(w, int)
    best = (0, None)
    for y in range(h):
        heights = np.where(mask[y], heights + 1, 0)
        stack: list[int] = []
        for x in range(w + 1):
            cur = heights[x] if x < w else 0
            start = x
            while stack and heights[stack[-1]] >= cur:
                top = stack.pop()
                left = stack[-1] + 1 if stack else 0
                area = heights[top] * (x - left)
                if area > best[0]:
                    best = (area, (left, y - heights[top] + 1, x - left, heights[top]))
                start = left
            stack.append(x)
            del start
    return best[1]


def sample_on_background(img: np.ndarray) -> np.ndarray | None:
    """A sample lying on a plain background (a table, a museum mount): the background's colour is read from the
    photo's border, everything clearly different is the sample, and the largest rectangle inside the sample (in its
    own orientation) is used, so a frayed or irregular edge brings no background in."""
    h, w = img.shape[:2]
    k = 400 / max(h, w)
    small = cv2.resize(img, (max(8, round(w * k)), max(8, round(h * k))), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    sh, sw = lab.shape[:2]
    b = max(2, round(min(sh, sw) * 0.03))
    ring = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    bg = np.median(ring, 0)
    spread = float(np.median(np.linalg.norm(ring - bg, axis=1)))
    if spread > 10:
        return None  # no plain background around: the material fills the photo
    dist = np.linalg.norm(lab - bg, axis=2)
    mask = (dist > max(14.0, 3 * spread)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    share = stats[big, cv2.CC_STAT_AREA] / (sh * sw)
    if not 0.12 <= share <= 0.95:
        return None
    comp = (labels == big).astype(np.uint8)
    pts = cv2.findNonZero(comp)
    (cx, cy), _, angle = cv2.minAreaRect(pts)
    # Straighten the component, find the largest upright rectangle inside it, and turn its corners back.
    rot = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    size = (sw * 2, sh * 2)
    rot[:, 2] += [size[0] / 2 - cx, size[1] / 2 - cy]
    upright = cv2.warpAffine(comp, rot, size, flags=cv2.INTER_NEAREST)
    upright = cv2.erode(upright, np.ones((3, 3), np.uint8))
    rect = _largest_rect(upright > 0)
    if rect is None or rect[2] * rect[3] < 0.5 * stats[big, cv2.CC_STAT_AREA]:
        return None
    x, y, rw, rh = rect
    corners = np.float64([[x, y], [x + rw, y], [x + rw, y + rh], [x, y + rh]])
    back = cv2.invertAffineTransform(rot)
    corners = corners @ back[:, :2].T + back[:, 2]
    return order(corners / k)


def find_swatch(img: np.ndarray) -> np.ndarray | None:
    """The sample's region: on a plain background first, else a straight-edged sample found by its edges."""
    on_background = sample_on_background(img)
    if on_background is not None:
        return on_background
    return _edge_swatch(img)


def _edge_swatch(img: np.ndarray) -> np.ndarray | None:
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
            # A frayed or irregular sample: its bounding quadrilateral (the region's straight extent) instead.
            rect = cv2.minAreaRect(hull)
            if cv2.contourArea(hull) < 0.8 * rect[1][0] * rect[1][1]:
                continue
            approx = cv2.boxPoints(rect).reshape(4, 1, 2).astype(np.int32)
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
            quad = order(approx.reshape(4, 2) / k)
            # Pull the corners a little inside, so a frayed edge or the background does not get in.
            centre = quad.mean(0)
            return centre + (quad - centre) * 0.94
    return None


def _sides(quad: np.ndarray) -> tuple[float, float]:
    tl, tr, br, bl = quad
    return (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2, (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2


def aspect(quad: np.ndarray, size: tuple[int, int]) -> float | None:
    """The real width/height of a rectangle seen as `quad` by a pinhole camera with square pixels and its principal
    point at the photo's centre (Zhang & He, whiteboard scanning). None when the view is too straight-on to tell."""
    w, h = size
    u0, v0 = w / 2, h / 2
    tl, tr, br, bl = (np.array([x, y, 1.0]) for x, y in quad)
    m1, m2, m3, m4 = tl, tr, bl, br
    d2, d3 = np.dot(np.cross(m2, m4), m3), np.dot(np.cross(m3, m4), m2)
    if abs(d2) < 1e-9 or abs(d3) < 1e-9:
        return None
    k2 = np.dot(np.cross(m1, m4), m3) / d2
    k3 = np.dot(np.cross(m1, m4), m2) / d3
    n2, n3 = k2 * m2 - m1, k3 * m3 - m1
    if abs(n2[2]) < 1e-6 or abs(n3[2]) < 1e-6:
        return None
    f2 = -((n2[0] * n3[0] - (n2[0] * n3[2] + n2[2] * n3[0]) * u0 + n2[2] * n3[2] * u0 * u0)
           + (n2[1] * n3[1] - (n2[1] * n3[2] + n2[2] * n3[1]) * v0 + n2[2] * n3[2] * v0 * v0)) / (n2[2] * n3[2])
    if not (0.3 * max(w, h)) ** 2 < f2 < (5 * max(w, h)) ** 2:
        return None
    a_inv = np.linalg.inv(np.array([[math.sqrt(f2), 0, u0], [0, math.sqrt(f2), v0], [0, 0, 1]]))
    q2, q3 = a_inv @ n2, a_inv @ n3
    return float(math.sqrt(np.dot(q2, q2) / np.dot(q3, q3)))


def homography(quad: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, int, int]:
    """Photo → straight-on rectangle; keeps the sides' resolution at the rectangle's real proportions."""
    w, h = _sides(quad)
    ratio = aspect(quad, size)
    if ratio and 0.1 < ratio < 10:
        area = w * h
        w, h = math.sqrt(area * ratio), math.sqrt(area / ratio)
    w, h = max(16, round(w)), max(16, round(h))
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    return cv2.getPerspectiveTransform(quad.astype(np.float32), dst).astype(np.float64), w, h


def locate(photo: np.ndarray, quad: list[list[float]] | None) -> tuple[np.ndarray, bool, bool]:
    """The region's corners in photo pixels, whether they were found automatically, and whether the material's
    edges are known (a found swatch or the user's corners: then a turned pattern is the design, not the camera)."""
    h, w = photo.shape[:2]
    if quad is not None:
        q = np.array(quad, np.float64).reshape(4, 2)
        if not np.all((q >= -0.01) & (q <= 1.01)):
            raise TextureError("The corners must lie inside the photo.")
        region = order(np.clip(q, 0, 1) * [w - 1, h - 1])
        if cv2.contourArea(region.astype(np.float32)) < 0.01 * w * h:
            raise TextureError("The marked area is too small. Drag the corners around more of the material.")
        return region, False, True
    found = find_swatch(photo)
    if found is not None:
        return found, True, True
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64), True, False
