"""Decorations as geometry: the lines, grooves and strips on a part's front face, found in the photo (no AI call).

  detect   the face straightened (its quad onto a rectangle), line segments found on it (OpenCV's line segment
           detector), the two edges of one groove merged into one line (its width measured when both show),
           collinear pieces joined, ends snapped onto the face's edges and onto the lines they meet (a T, a corner).
           A line hugging the face's border is the border (or a frame), never a decoration.
  refine   each path the reading declared moved onto the photo's own line where one runs along it (straight
           segments); a declared path with no such line stays as read, marked unconfirmed.

Coordinates: (u, v) fractions of the face, origin top left. Straight lines only are detected: curves come from the
reading (its points), which the geometry follows as given.
"""

from __future__ import annotations

from typing import Any

import numpy as np

WORK_PX = 900  # the straightened face is scaled so its longer side is about this many pixels
PIECE = 0.05  # a detected piece shorter than this share of the face's diagonal is noise
MIN_LEN = 0.15  # a decoration line at least this share of the diagonal (after joining its pieces)
BORDER = 0.035  # within this share of an edge, along it: the edge itself
ANGLE = 6.0  # degrees: two pieces this close in direction can be one line
OFFSET = 0.02  # share of the diagonal: two parallel pieces this close are one groove's two edges
GAP = 0.08  # share of the diagonal: collinear pieces this far apart are still one line
SNAP = 0.05  # share of the diagonal: an end this close to an edge or a line meets it
MATCH_ANGLE = 10.0
MATCH_DIST = 0.06


def _segments(face: np.ndarray, valid: np.ndarray | None) -> tuple[list[np.ndarray], float, float]:
    import cv2

    h, w = face.shape[:2]
    s = WORK_PX / max(h, w)
    gray = cv2.cvtColor(face, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_CUBIC)
    H, W = gray.shape
    found = cv2.createLineSegmentDetector(0).detect(gray)[0]
    if found is None:
        return [], W, H
    mask = cv2.resize(valid.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 if valid is not None else None
    diag = float(np.hypot(W, H))
    out = []
    for x0, y0, x1, y1 in found.reshape(-1, 4):
        p, q = np.array([x0, y0], float), np.array([x1, y1], float)
        if np.linalg.norm(q - p) < PIECE * diag:
            continue
        if mask is not None:
            mid = ((p + q) / 2).astype(int)
            if not mask[min(max(mid[1], 0), H - 1), min(max(mid[0], 0), W - 1)]:
                continue
        bx, by = BORDER * W, BORDER * H
        along_edge = (max(p[0], q[0]) < bx or min(p[0], q[0]) > W - bx or max(p[1], q[1]) < by or min(p[1], q[1]) > H - by)
        if along_edge:
            continue
        out.append(np.array([p, q]))
    return out, W, H


def _merge(segs: list[np.ndarray], diag: float) -> list[dict[str, Any]]:
    """Pieces of one line (and the two edges of one groove) joined: union-find over direction, offset and gap."""
    n = len(segs)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    info = []
    for s in segs:
        d = s[1] - s[0]
        ang = float(np.degrees(np.arctan2(d[1], d[0]))) % 180
        u = d / max(np.linalg.norm(d), 1e-9)
        info.append((ang, u, np.array([-u[1], u[0]])))
    for i in range(n):
        for j in range(i + 1, n):
            da = abs(info[i][0] - info[j][0])
            if min(da, 180 - da) > ANGLE:
                continue
            u, nrm = info[i][1], info[i][2]
            if abs(float(np.dot(segs[j].mean(0) - segs[i].mean(0), nrm))) > OFFSET * diag:
                continue
            ti = sorted(float(np.dot(p, u)) for p in segs[i])
            tj = sorted(float(np.dot(p, u)) for p in segs[j])
            if max(ti[0], tj[0]) - min(ti[1], tj[1]) > GAP * diag:
                continue
            parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    lines = []
    for members in groups.values():
        lengths = np.array([np.linalg.norm(segs[k][1] - segs[k][0]) for k in members])
        ref = info[members[int(np.argmax(lengths))]][1]
        u = np.sum([(info[k][1] if np.dot(info[k][1], ref) >= 0 else -info[k][1]) * lengths[i] for i, k in enumerate(members)], axis=0)
        u /= max(np.linalg.norm(u), 1e-9)
        nrm = np.array([-u[1], u[0]])
        pts = np.concatenate([segs[k] for k in members])
        offsets = pts @ nrm
        centre = float(np.average(np.concatenate([segs[k] @ nrm for k in members]), weights=np.repeat(lengths, 2)))
        t = pts @ u
        p0, p1 = u * t.min() + nrm * centre, u * t.max() + nrm * centre
        spread = float(offsets.max() - offsets.min())
        lines.append({"p": p0, "q": p1, "u": u, "n": nrm, "length": float(t.max() - t.min()), "edges": 2 if spread > 1.5 else 1, "width": spread})
    return [ln for ln in lines if ln["length"] >= MIN_LEN * diag]


def _intersect(p: np.ndarray, d: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Where the line p + t·d meets the line through a, b (None when parallel)."""
    e = b - a
    den = d[0] * e[1] - d[1] * e[0]
    if abs(den) < 1e-9:
        return None
    t = ((a[0] - p[0]) * e[1] - (a[1] - p[1]) * e[0]) / den
    return p + t * d


def _snap(lines: list[dict[str, Any]], W: float, H: float, diag: float) -> None:
    edges = [(np.array([0, 0.0]), np.array([W, 0.0])), (np.array([W, 0.0]), np.array([W, H])), (np.array([W, H]), np.array([0, H])), (np.array([0, H]), np.array([0, 0.0]))]
    tol = SNAP * diag
    for ln in lines:
        for key, sign in (("p", -1), ("q", 1)):
            end = ln[key]
            best, dist = None, tol
            for other in lines:
                if other is ln:
                    continue
                hit = _intersect(end, ln["u"], other["p"], other["q"])
                if hit is None:
                    continue
                t = float(np.dot(hit - other["p"], other["u"]))
                if -tol <= t <= other["length"] + tol and np.linalg.norm(hit - end) < dist:
                    best, dist = hit, float(np.linalg.norm(hit - end))
            for a, b in edges:
                hit = _intersect(end, ln["u"], a, b)
                if hit is not None and np.linalg.norm(hit - end) < dist and -1 <= hit[0] <= W + 1 and -1 <= hit[1] <= H + 1:
                    best, dist = hit, float(np.linalg.norm(hit - end))
            if best is not None:
                ln[key] = best


def detect(face: np.ndarray, valid: np.ndarray | None = None) -> list[dict[str, Any]]:
    """The decoration lines on a straightened face: [{type, shape, points, widthFrac, confidence, source}]."""
    segs, W, H = _segments(face, valid)
    if not segs:
        return []
    diag = float(np.hypot(W, H))
    lines = _merge(segs, diag)
    _snap(lines, W, H, diag)
    out = []
    for ln in lines:
        p, q = np.clip(ln["p"], 0, [W, H]), np.clip(ln["q"], 0, [W, H])
        if np.linalg.norm(q - p) < MIN_LEN * diag:
            continue
        conf = min(1.0, 0.4 + 1.2 * ln["length"] / diag) * (1.0 if ln["edges"] == 2 else 0.8)
        out.append({"type": "groove", "shape": "line", "points": [[round(float(p[0] / W), 4), round(float(p[1] / H), 4)], [round(float(q[0] / W), 4), round(float(q[1] / H), 4)]],
                    "widthFrac": round(ln["width"] / diag, 5) if ln["edges"] == 2 else None, "confidence": round(conf, 2), "evidence": "visible", "source": "photo"})
    return out


def _seg_match(a: np.ndarray, b: np.ndarray, line: dict[str, Any], aspect: float) -> float | None:
    """How far the declared segment a→b lies from a detected line (None when it does not run along it)."""
    s = np.array([aspect, 1.0])
    p, q = np.array(line["points"][0]) * s, np.array(line["points"][1]) * s
    a, b = a * s, b * s
    d1, d2 = b - a, q - p
    ang = abs(np.degrees(np.arctan2(d1[1], d1[0]) - np.arctan2(d2[1], d2[0]))) % 180
    if min(ang, 180 - ang) > MATCH_ANGLE:
        return None
    u = d2 / max(np.linalg.norm(d2), 1e-9)
    nrm = np.array([-u[1], u[0]])
    dist = max(abs(float(np.dot(a - p, nrm))), abs(float(np.dot(b - p, nrm)))) / float(np.hypot(aspect, 1.0))
    return dist if dist <= MATCH_DIST else None


def refine(declared: list[dict[str, Any]], detected: list[dict[str, Any]], aspect: float) -> list[dict[str, Any]]:
    """The declared paths, each straight segment moved onto the photo line running along it. `aspect`: the face's
    width / height (distances are measured in real proportions). Detected lines no declared path explains are added
    when they are strong (long, both groove edges seen)."""
    used: set[int] = set()
    out = []
    for d in declared:
        d = dict(d)
        pts = [np.array(p, float) for p in d.get("points") or []]
        if d.get("shape") in ("line", "polyline", "polygon") and len(pts) >= 2:
            confirmed = 0
            pairs = list(zip(pts, pts[1:])) + ([(pts[-1], pts[0])] if d.get("closed") or d.get("shape") == "polygon" else [])
            for a, b in pairs:
                hits = [(m, i) for i, ln in enumerate(detected) if (m := _seg_match(a, b, ln, aspect)) is not None]
                if not hits:
                    continue
                _, i = min(hits)
                used.add(i)
                confirmed += 1
                p, q = np.array(detected[i]["points"][0]), np.array(detected[i]["points"][1])
                u = (q - p) / max(np.linalg.norm(q - p), 1e-9)
                for v in (a, b):  # onto the photo's line, keeping where along it the reading put the end
                    v[:] = p + np.dot(v - p, u) * u
                if d.get("widthMm") is None and detected[i].get("widthFrac"):
                    d["widthFrac"] = detected[i]["widthFrac"]
            d["points"] = [[round(float(np.clip(v[0], 0, 1)), 4), round(float(np.clip(v[1], 0, 1)), 4)] for v in pts]
            d["photoConfirmed"] = f"{confirmed}/{len(pairs)}"
            if not confirmed:
                d["confidence"] = round(min(float(d.get("confidence") or 0.5), 0.4), 2)
        out.append(d)
    out += [ln for i, ln in enumerate(detected) if i not in used and ln.get("widthFrac") and ln["confidence"] >= 0.75]
    return out


def face_of(rgb: np.ndarray, quad: list[list[float]], exclusions: list[dict[str, Any]] | None = None):
    """A part's straightened face in the photo and its valid pixels (its mounted parts and excluded regions masked)."""
    import cv2

    from app.services import materials

    h, w = rgb.shape[:2]
    mask = np.full((h, w), 255, np.uint8)
    for e in exclusions or []:
        cv2.fillPoly(mask, [np.array([[p[0] * w, p[1] * h] for p in e["quad"]], np.int32)], 0)
    face, valid = materials.rectify(rgb, mask, quad)
    if face is None or min(face.shape[:2]) < 24:
        return None, None
    return face, valid


def for_part(rgb: np.ndarray, quad: list[list[float]], exclusions: list[dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], float]:
    """The lines on a part's face in the photo, and the face's aspect in the image (width / height)."""
    face, valid = face_of(rgb, quad, exclusions)
    if face is None:
        return [], 1.0
    return detect(face, valid), face.shape[1] / face.shape[0]


REGION_GAP = 10.0  # CIELAB lightness: a jump this large between cells is a second finish; smaller is the light
REGION_MIN = 0.03  # of the face: a smaller cell is a sliver between lines, not a finish area


def regions(face: np.ndarray, valid: np.ndarray | None, lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The face cut into cells by its lines (each line run on to the face's edge or the line it meets), and the
    cells grouped by colour: [{polygon (u, v), share, rgb (the photo's median, 0..1), group}] with group 0 the
    largest finish. One group: a single finish, no regions."""
    import cv2

    if not lines:
        return []
    H, W = face.shape[:2]
    cut = np.zeros((H, W), np.uint8)
    for ln in lines:
        (u0, v0), (u1, v1) = ln["points"][0], ln["points"][-1]
        cv2.line(cut, (int(round(u0 * (W - 1))), int(round(v0 * (H - 1)))), (int(round(u1 * (W - 1))), int(round(v1 * (H - 1)))), 255, max(3, int(0.012 * max(H, W))))
    free = (cut == 0).astype(np.uint8)
    n, labels = cv2.connectedComponents(free, connectivity=4)
    lab = cv2.cvtColor(face, cv2.COLOR_RGB2LAB).astype(float)
    ok = valid > 0 if valid is not None else np.ones((H, W), bool)
    cells = []
    for i in range(1, n):
        m = labels == i
        share = float(m.sum() / (H * W))
        px = m & ok
        if share < REGION_MIN or px.sum() < 50:
            continue
        # the cell grown back to the middle of its lines: neighbouring cells meet on the line's centre
        grown = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(2, int(0.007 * max(H, W)))) > 0
        cs, _ = cv2.findContours(grown.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        poly = cv2.approxPolyDP(c, 0.004 * cv2.arcLength(c, True), True)[:, 0, :]
        if len(poly) < 3:
            continue
        cells.append({"polygon": [[round(float(np.clip(x / (W - 1), 0, 1)), 4), round(float(np.clip(y / (H - 1), 0, 1)), 4)] for x, y in poly],
                      "share": round(share, 3), "lab": np.median(lab[px], axis=0), "rgb": (np.median(face[px], axis=0) / 255).round(4).tolist()})
    if len(cells) < 2:
        return []
    # Two finishes at most, split by lightness at its largest jump between cells (light across one face varies its
    # lightness gradually; a second finish is a jump).
    L = np.array([c["lab"][0] * 100 / 255 for c in cells])
    wts = np.array([c["share"] for c in cells])
    order = np.argsort(L)
    jumps = np.diff(L[order])
    k = int(np.argmax(jumps)) + 1
    if jumps[k - 1] < REGION_GAP:
        return []
    dark, light = order[:k], order[k:]
    groups = sorted([dark, light], key=lambda g: -wts[g].sum())
    out = []
    for gi, g in enumerate(groups):
        rgb = np.average([cells[i]["rgb"] for i in g], axis=0, weights=wts[g]).round(4).tolist()
        for i in g:
            out.append({"polygon": cells[i]["polygon"], "share": cells[i]["share"], "rgb": rgb, "group": gi})
    return out


def finishes(face: np.ndarray, valid: np.ndarray | None, lines: list[dict[str, Any]]) -> dict[str, Any] | None:
    """regions(), with the face's overall median colour (what a whole-part sample sees) and the main finish's colour:
    {cells, face, main} or None for a single finish."""
    cells = regions(face, valid, lines)
    if not cells:
        return None
    ok = valid > 0 if valid is not None else np.ones(face.shape[:2], bool)
    return {"cells": cells, "face": (np.median(face[ok], axis=0) / 255).round(4).tolist(), "main": next(c["rgb"] for c in cells if c["group"] == 0)}
