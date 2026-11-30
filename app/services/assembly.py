"""Constraint-based furniture assembly: physical parts placed by their ROLE in a consistent structure, sized by the
overall measurements, positioned from the perspective-corrected front face. Not photographed rectangles made solid.

  1. front plane    the object's front-face quad in the photo → a homography onto a W × H rectangle (perspective
                    removed). Each part's front-face corners go through it: its true position on the front.
  2. carcass        (storage pieces) left and right sides, top, base, back, plinth and crown trim of ONE carcass:
                    each at its role's place, every board the board thickness (never the photographed width: a side
                    seen at an angle looks wide, it is not thick). Missing sides / top / base / back are inferred one by
                    one and marked estimated; a part already listed under another name is never added twice.
  3. fronts         doors, drawer fronts and fixed panels inside the opening the carcass leaves, edges snapped to the
                    opening and to their neighbours; sliding doors on two tracks (one in front of the other, the
                    same width, overlapping); hinged doors flush with the carcass front.
  4. assemblies     a logical assembly (a mirrored door) is a parent, never a solid: its frame is a frame with a real
                    opening and its pane sits in that opening; mouldings are raised / recessed geometry on their part.
  5. other pieces   (tables, beds, chairs…) parts placed from their front rectangle with their role's depth.

Coordinates: metres, x across (centre 0), y up (floor 0), z depth (front +z). Each placed part: {id, name, kind,
assembly, lo, hi, geometry, opening, mouldings, estimated, spec}.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from app.services import layout

BOARD = 0.018
BACK = 0.006
DOOR = 0.018
SLIDING = 0.02
PANE = 0.004
TRACK_GAP = 0.006  # between two sliding tracks
OVERLAP = 0.04  # sliding doors overlap this much
EQUAL_DOORS = 0.06  # sliding doors filling an opening within this share of one width: one door size
SNAP = 0.05  # two fronts this close (share of the width) are neighbours meeting at one seam
# Construction fallbacks, used only where the photo gives no measurement (never imposed on what it shows):
SNAP_EDGE = 0.02  # a front's edge this close (share of the size) to the opening meets it; wider gaps are the design's
SNAP_FULL = 0.08  # ... when the reading says the doors are full height
MIN_FRAME = 0.006  # a frame border narrower than this is not buildable: the mirror is mounted frameless
PLINTH_MIN = 0.012  # a thin bottom edge
PLINTH_SETBACK = 0.03  # a recessed plinth stands this far behind the front
EVIDENCE = 0.5  # a design measurement below this confidence is not used
HANDLE_PROUD = 0.025
TRACK_H = 0.012  # a sliding track's profile height
RUNNER = 0.0125  # a drawer runner, each side of the drawer box
DRAWER_WALL = 0.012  # a drawer box's sides, back and bottom (estimated: the photo never shows them)
DRAWER_DEPTH = 0.5  # the deepest drawer box; less where the carcass is shallower
DRAWER_CLEAR = 0.02  # behind a drawer box, before the back panel
RAIL_R = 0.0125  # a hanging rail's radius (services/wardrobe.py)
RAIL_CUP = 0.02  # the radius of the cups that carry it at each end
LED_W, LED_T = 0.012, 0.004  # an LED strip profile's width and thickness
LED_COLOUR = "#FFE3B5"  # warm white, when the photo does not show the light's colour

FRONT_KINDS = {"door", "sliding_door", "drawer_front", "fixed_panel"}
CARCASS_KINDS = {"side_panel", "top_panel", "crown_trim", "base_panel", "plinth", "back_panel"}
INSIDE_KINDS = {"shelf", "divider"}
HARDWARE = {"handle", "knob"}
STORAGE = {"wardrobe", "cabinet", "bookshelf", "tv", "dresser", "desk"}


def _words(c: dict[str, Any]) -> str:
    return f"{c.get('id') or ''} {c.get('name') or ''}".lower().replace("_", " ")


# A reading without part kinds (made before they existed) is placed by its names. Order matters: "door handle" is a
# handle, "mirror door frame" a frame, "plinth drawer" a drawer.
_NAMED = (("handle", r"\b(handle|pull|grip)s?\b"), ("knob", r"\bknobs?\b"), ("door_frame", r"\bframe\b.*\bdoor\b|\bdoor\b.*\bframe\b"),
          ("mirror", r"^(?!.*\bdoor\b).*\bmirror\b"), ("glass", r"^(?!.*\bdoor\b).*\bglass\b"),
          ("drawer_front", r"\bdrawers?\b(?! (pedestal|unit|cabinet|chest))"),
          ("sliding_door", r"\bsliding\b"), ("door", r"\bdoors?\b"), ("shelf", r"\bshel(f|ves)\b"), ("divider", r"\b(divider|partition)\b"),
          ("plinth", r"\b(plinth|kick|skirting)\b"), ("crown_trim", r"\b(crown|cornice|top trim)\b"), ("side_panel", r"\bside\b"),
          ("top_panel", r"\btop panel\b|^top\b|\btop\b(?!.*\btable)"), ("base_panel", r"\b(base|bottom) panel\b"), ("back_panel", r"\bback panel\b"),
          ("tabletop", r"\b(tabletop|table top|desk top|worktop)\b"), ("leg", r"\blegs?\b"), ("headboard", r"\bheadboard\b"), ("footboard", r"\bfootboard\b"),
          ("seat", r"\bseat\b"), ("backrest", r"\bback ?rest\b"), ("armrest", r"\barm ?rest|\barms?\b"), ("rail", r"\b(rail|apron)\b"),
          ("carcass", r"\b(body|carcass|cabinet|case|frame)\b"))


def kind_of(c: dict[str, Any]) -> str:
    """The part's kind: the reading's, else from its name."""
    if c.get("kind") and c.get("kind") != "other":
        return c["kind"]
    words = _words(c)
    for kind, pattern in _NAMED:
        if re.search(pattern, words):
            if kind == "carcass" and not (c.get("box") and (c["box"][2] - c["box"][0]) * (c["box"][3] - c["box"][1]) >= 0.6):
                continue  # only the whole body is the carcass; a "frame" elsewhere stays a part
            return kind
    return "other"


# ---- 1. perspective: the photo's front face onto the front plane ----


def homography(quad: list[list[float]]) -> np.ndarray:
    """Image points (fractions) → front-plane fractions (u right, v down, 0..1 over the object's front face)."""
    import cv2

    src = np.array(quad, np.float32)
    dst = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def to_front(H: np.ndarray, pts) -> np.ndarray:
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def valid_quad(q: Any, min_area: float = 1e-4) -> bool:
    """Four image corners, top-left → top-right → bottom-right → bottom-left: convex, in that order (clockwise on the
    image), not degenerate, and no edge more than 4× its opposite one (a homography from it is stable)."""
    try:
        p = np.asarray(q, float)
    except (TypeError, ValueError):
        return False
    if p.shape != (4, 2) or not np.isfinite(p).all():
        return False
    e = [p[(i + 1) % 4] - p[i] for i in range(4)]
    if not all(e[i][0] * e[(i + 1) % 4][1] - e[i][1] * e[(i + 1) % 4][0] > 0 for i in range(4)):
        return False
    area = 0.5 * abs(sum(p[i, 0] * p[(i + 1) % 4, 1] - p[(i + 1) % 4, 0] * p[i, 1] for i in range(4)))
    n = [np.linalg.norm(v) for v in e]
    return area >= min_area and all(max(n[i], n[i + 2]) <= 4 * max(min(n[i], n[i + 2]), 1e-9) for i in (0, 1))


def box_quad(box: list[float], obj_box: list[float]) -> list[list[float]]:
    """A part's box (fractions of the object's box, as photographed) as its corners in the image."""
    o = obj_box
    x0, y0 = o[0] + box[0] * (o[2] - o[0]), o[1] + box[1] * (o[3] - o[1])
    x1, y1 = o[0] + box[2] * (o[2] - o[0]), o[1] + box[3] * (o[3] - o[1])
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def front_rect(c: dict[str, Any], H: np.ndarray | None, obj_box: list[float] | None) -> list[float] | None:
    """[u0, v0, u1, v1] of the part's front face on the front plane (0..1). One coordinate pipeline for every part:
    image corners → the front-plane homography. A part read with only a box has its box turned into image corners
    first (through the object's box in the image), never taken as already corrected. With no homography, the box."""
    if c.get("frontRect"):  # a measured override (a visual correction): already on the front plane
        return list(c["frontRect"])
    if H is not None:
        quad = c["quad"] if valid_quad(c.get("quad")) else box_quad(c["box"], obj_box) if c.get("box") and obj_box else None
        if quad:
            q = to_front(H, quad)
            u0, u1 = (q[0, 0] + q[3, 0]) / 2, (q[1, 0] + q[2, 0]) / 2
            v0, v1 = (q[0, 1] + q[1, 1]) / 2, (q[3, 1] + q[2, 1]) / 2
            return [float(min(u0, u1)), float(min(v0, v1)), float(max(u0, u1)), float(max(v0, v1))]
    if c.get("box"):
        return list(c["box"])
    return None


def front_quad(analysis: dict[str, Any], details: dict[str, Any]) -> list[list[float]] | None:
    """The object's front face in the image: the reading's when it is a valid quad, else the bounding box of its parts'
    front faces (no perspective correction: the conservative assumption)."""
    if valid_quad(analysis.get("frontQuad"), 0.01):
        return analysis["frontQuad"]
    quads = [p for c in analysis.get("components") or [] if valid_quad(c.get("quad")) and c.get("kind") in FRONT_KINDS for p in c["quad"]]
    if len(quads) >= 4:
        xs, ys = [p[0] for p in quads], [p[1] for p in quads]
        return [[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)]]
    return None


# ---- 2–4. the assembly ----


def _part(c: dict[str, Any] | None, pid: str, name: str, kind: str, lo, hi, **extra) -> dict[str, Any]:
    return {"id": pid, "name": name, "kind": kind, "lo": np.asarray(lo, float), "hi": np.asarray(hi, float), "spec": c,
            "assembly": (c or {}).get("assembly") or extra.pop("assembly", None), "geometry": extra.pop("geometry", "panel"),
            "estimated": extra.pop("estimated", False), **extra}


def _conf(m: dict[str, Any]) -> float:
    try:
        return float(m.get("confidence") or 0)
    except (TypeError, ValueError):
        return 0.0


def trim(design: dict[str, Any], key: str) -> dict[str, Any] | None:
    """A design measurement from the reading ({type, height, width}, fractions of the front), or None when it is
    missing or below EVIDENCE confidence: then the construction fallback applies."""
    m = design.get(key) if isinstance(design, dict) else None
    if not isinstance(m, dict) or _conf(m) < EVIDENCE:
        return None
    num = lambda k: float(np.clip(float(m.get(k) or 0), 0, 0.5)) if isinstance(m.get(k), (int, float)) else 0.0  # noqa: E731
    return {"type": str(m.get("type") or ""), "height": num("height"), "width": num("width"), "confidence": _conf(m)}


def _snap(value: float, targets: list[float], tol: float) -> float:
    near = [t for t in targets if abs(t - value) <= tol]
    return min(near, key=lambda t: abs(t - value)) if near else value


def is_sliding(c: dict[str, Any]) -> bool:
    """A door that slides sideways on a track (a drawer slides too, but out: it is not a sliding door)."""
    motion = c.get("motion") or {}
    return c.get("kind") == "sliding_door" or (c.get("kind") == "door" and motion.get("type") == "slide" and motion.get("direction") in (None, "left", "right"))


_ROLE_WORDS = (("led_strip", r"\b(led|leds|light|lights|lighting|lamp|illuminat\w*)\b"), ("track", r"\b(track|guide rail|runner)s?\b"),
               ("bracket", r"\bbrackets?\b"), ("hanging_rail", r"\b(hanging|clothes|coat|rod|rail|pole)s?\b"),
               ("decorative_strip", r"\b(strip|inlay|trim strip)s?\b"))
ACCESSORY_TYPES = ("hanging_rail", "track", "led_strip", "bracket", "decorative_strip")


def accessory_role(c: dict[str, Any]) -> str | None:
    """What an accessory is: the reading's accessoryType, its kind, else its name (a rail inside a wardrobe hangs
    clothes; a rail under its doors is their track)."""
    said = str(c.get("accessoryType") or "").lower()
    if said in ACCESSORY_TYPES:
        return said
    kind = c.get("kind")
    if kind in ("led_strip", "hanging_rail", "track"):
        return kind
    if kind not in ("rail", "other", "accessory", "lighting"):
        return None
    words = _words(c)
    for role, pattern in _ROLE_WORDS:
        if re.search(pattern, words):
            return role
    return "led_strip" if kind == "lighting" else "hanging_rail" if kind == "rail" else None


def _track_of(sliders: list[dict[str, Any]], rects: dict[str, list[float]], W: float) -> dict[str, int]:
    """Each sliding door's track (0: the front one): the reading's when it gives every door's; else neighbours
    (overlapping or side by side) on alternate tracks, the widest-looking door in front (it hides the others' edges)."""
    said: dict[str, int] = {}
    for c in sliders:
        t = c.get("track")
        if isinstance(t, (int, float)) and not isinstance(t, bool) and 0 <= t <= 3:
            said[c["id"]] = int(t)
        elif t in ("front", "back"):
            said[c["id"]] = 0 if t == "front" else 1
    if len(said) == len(sliders):
        return said
    order = sorted(sliders, key=lambda c: rects[c["id"]][0])
    out: dict[str, int] = {}
    for prev, c in zip([None, *order], order):
        out[c["id"]] = 0 if prev is None or rects[c["id"]][0] > rects[prev["id"]][2] + SNAP else 1 - out[prev["id"]]
    widest = max(order, key=lambda c: rects[c["id"]][2] - rects[c["id"]][0])
    if out[widest["id"]] == 1:
        out = {k: 1 - v for k, v in out.items()}
    return out


def _place_sliding(sliders: list[dict[str, Any]], rects: dict[str, list[float]], tracks: dict[str, int], opening: tuple[float, float, float, float],
                   front_z: float, W: float, H: float) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], str]:
    """Sliding doors as photographed: each its own width and place, edges meeting the opening where the photo puts them
    there (doors filling the opening within EQUAL_DOORS of one width are one size: the photo's error, not the design). Neighbours on different tracks overlap (the rear door runs OVERLAP under the front
    one's edge, which stays where the photo shows it); on one track they meet."""
    ox0, ox1, oy0, oy1 = opening
    order = sorted(sliders, key=lambda c: rects[c["id"]][0])
    xs = {c["id"]: [_snap(-W / 2 + rects[c["id"]][0] * W, [ox0, ox1], SNAP_EDGE * W), _snap(-W / 2 + rects[c["id"]][2] * W, [ox0, ox1], SNAP_EDGE * W)] for c in order}
    for a, b in zip(order, order[1:]):
        ra, rb = xs[a["id"]], xs[b["id"]]
        if rb[0] > ra[1] + SNAP * W:
            continue  # a gap the photo shows between them
        seam = (ra[1] + rb[0]) / 2
        if tracks[a["id"]] == tracks[b["id"]]:
            ra[1], rb[0] = seam - 0.001, seam + 0.001
        elif tracks[a["id"]] < tracks[b["id"]]:
            ra[1], rb[0] = seam, seam - OVERLAP
        else:
            ra[1], rb[0] = seam + OVERLAP, seam
    # A run of doors filling the opening whose widths differ by no more than a photo's error: one door size, as made.
    ws = [xs[c["id"]][1] - xs[c["id"]][0] for c in order]
    contiguous = all(xs[b["id"]][0] <= xs[a["id"]][1] + 0.002 for a, b in zip(order, order[1:]))
    if len(order) > 1 and contiguous and abs(xs[order[0]["id"]][0] - ox0) < 1e-6 and abs(xs[order[-1]["id"]][1] - ox1) < 1e-6 \
            and (max(ws) - min(ws)) <= EQUAL_DOORS * float(np.mean(ws)):
        laps = [xs[a["id"]][1] - xs[b["id"]][0] for a, b in zip(order, order[1:])]
        w = (ox1 - ox0 + sum(laps)) / len(order)
        x = ox0
        for i, c in enumerate(order):
            xs[c["id"]] = [x, x + w]
            x += w - (laps[i] if i < len(laps) else 0)
    placed = {}
    for c in order:
        r = rects[c["id"]]
        x0, x1 = max(min(xs[c["id"]]), ox0), min(max(xs[c["id"]]), ox1)
        y1 = min(_snap(H - r[1] * H, [oy1], SNAP_FULL * H), oy1)
        y0 = max(_snap(H - r[3] * H, [oy0], SNAP_FULL * H), oy0)
        z1 = front_z - tracks[c["id"]] * (SLIDING + TRACK_GAP)
        placed[c["id"]] = (np.array([x0, y0, z1 - SLIDING]), np.array([x1, y1, z1]))
    n = max(tracks.values()) + 1
    widths = ", ".join(f"{placed[c['id']][1][0] - placed[c['id']][0][0]:.2f}" for c in order)
    return placed, f"{len(order)} sliding door(s) on {n} track(s), widths as photographed ({widths} m)."


def is_storage(family: str, comps: list[dict[str, Any]]) -> bool:
    kinds = {c.get("kind") for c in comps}
    return family in STORAGE or bool(kinds & (CARCASS_KINDS | {"door", "sliding_door", "drawer_front", "shelf"})) and "tabletop" not in kinds


def assemble(analysis: dict[str, Any], details: dict[str, Any], size: tuple[float, float, float], family: str) -> dict[str, Any]:
    """{"parts": physical parts placed, "assemblies": logical parents, "notes": what was inferred or uncertain,
    "frontPlane": the homography's quad}."""
    W, H, D = size
    comps = [{**c, "kind": kind_of(c)} for c in analysis.get("components") or []]
    by_id = {c["id"]: c for c in comps}
    # A part that other parts name as their assembly is logical (the door of a frame and a mirror), whatever its flag.
    # A handle naming its door does not make the door logical: hardware mounts on a part, it does not compose one.
    parents = {c.get("assembly") for c in comps if c.get("assembly") and c["kind"] not in HARDWARE}
    logical = {c["id"] for c in comps if c.get("logical") or c["id"] in parents or c.get("kind") == "carcass"}
    quad = front_quad(analysis, details)
    Hm = homography(quad) if quad else None
    obj_box = details.get("bbox")
    notes: list[str] = []

    def rect(c):
        r = front_rect(c, Hm, obj_box)
        return None if r is None else [min(max(v, -0.05), 1.05) for v in r]

    def x_of(u):
        return -W / 2 + u * W

    def y_of(v):
        return H - v * H

    physical = [c for c in comps if c["id"] not in logical and c.get("complexity") != "complex" and c.get("decoration") not in ("carved", "upholstered")]
    parts: list[dict[str, Any]] = []
    assemblies = [{"id": c["id"], "name": c.get("name") or c["id"], "kind": c.get("kind"), "motion": c.get("motion"), "assembly": c.get("assembly"), "spec": c}
                  for c in comps if c["id"] in logical]
    if not is_storage(family, comps):
        return {"parts": _loose(physical, rect, W, H, D), "assemblies": assemblies, "notes": notes, "frontPlane": quad}

    kinds: dict[str, list[dict[str, Any]]] = {}
    for c in physical:
        kinds.setdefault(c.get("kind") or "other", []).append(c)

    # ---- carcass: one structure, each board at its role's place ----
    design = analysis.get("design") or {}
    plinth = (kinds.get("plinth") or [None])[0]
    crown = (kinds.get("crown_trim") or [None])[0]
    # A crown is a part of its own, only on evidence: a crown component, or the reading's measured top trim. A top
    # panel seen from above is the carcass's top board: its photographed depth is never a trim's height.
    top_trim, base_m = trim(design, "topTrim"), trim(design, "base")
    if crown and not valid_quad(crown.get("quad")) and top_trim and top_trim["type"] in ("none", "thin_edge", "overhang", "recessed"):
        notes.append(f"{crown.get('name') or 'Crown'}: not built (the front shows {top_trim['type'].replace('_', ' ')} at the top).")
        crown = None
    if crown is None and not (top_trim and top_trim["type"] in ("none", "thin_edge", "overhang", "recessed")):
        # A top panel whose corners lie ON the front face (below its top edge), thicker than a board: a band across the
        # top front (a header or trim the photo shows). One whose corners map above the front is its top surface seen
        # from above: never a trim, whatever its photographed depth.
        crown = next((c for c in kinds.get("top_panel", []) if valid_quad(c.get("quad")) and rect(c) and rect(c)[1] >= -0.01
                      and (rect(c)[3] - rect(c)[1]) * H > BOARD), None)
    crown_h = BOARD
    if crown and rect(crown):
        crown_h = (rect(crown)[3] - rect(crown)[1]) * H
    elif top_trim and top_trim["type"] in ("crown", "header_panel") and top_trim["height"]:
        crown = {"id": "crown_trim", "name": "Crown trim", "kind": "crown_trim"}
        crown_h = top_trim["height"] * H
    crown_h = float(np.clip(crown_h, BOARD, 0.15 * H))
    plinth_h = (rect(plinth)[3] - rect(plinth)[1]) * H if plinth and rect(plinth) else 0.0
    if base_m and base_m["height"] and not (plinth and valid_quad(plinth.get("quad"))):
        plinth_h = base_m["height"] * H  # measured on the straightened front
    if base_m and base_m["type"] in ("none", "legs") and not (plinth and valid_quad(plinth.get("quad"))):
        plinth_h = 0.0
    plinth_h = float(np.clip(plinth_h, PLINTH_MIN, 0.2 * H)) if plinth_h else 0.0
    legs = [c for c in kinds.get("leg", []) if rect(c)]
    legs_h = 0.0
    if legs and not (plinth and valid_quad(plinth.get("quad"))):
        # Legs the photo shows carry the carcass: it stands on them (no plinth under it).
        legs_h = float(np.clip(max((rect(c)[3] - max(rect(c)[1], 0)) * H for c in legs), 0.03, 0.3 * H))
        plinth_h = 0.0
    if plinth_h and plinth is None:
        plinth = {"id": "plinth", "name": "Plinth", "kind": "plinth", "color": None}
    setback = PLINTH_SETBACK if base_m and base_m["type"] == "recessed_plinth" else 0.0
    doors_m = design.get("doors") if isinstance(design.get("doors"), dict) else {}
    full_height = bool(doors_m.get("fullHeight")) and _conf(doors_m) >= EVIDENCE
    front_z = D / 2
    # The front zone: the depth the fronts occupy at the front of the carcass. Top, base, back and shelves stop behind it
    # so no door ever runs through them; the sides frame it, the crown and plinth close it above and below. Sliding
    # doors run on their tracks at the very front; every other front (drawers, hinged doors) sits behind the tracks so a
    # sliding door passes in front of it.
    sliders = [c for c in comps if is_sliding(c) and (c["id"] in logical or c in physical) and rect(c)]
    tracks = _track_of(sliders, {c["id"]: rect(c) for c in sliders}, W) if sliders else {}
    n_tracks = max(tracks.values(), default=-1) + 1
    others = any(c.get("kind") in FRONT_KINDS and not is_sliding(c) for c in comps)
    slide_zone = n_tracks * SLIDING + max(n_tracks - 1, 0) * TRACK_GAP
    behind = slide_zone + TRACK_GAP if n_tracks else 0.0  # how far the other fronts sit behind the front face
    zone = (behind + DOOR) if (others or not n_tracks) else slide_zone
    inner_front = front_z - zone
    sides = {"left": None, "right": None}
    for c in kinds.get("side_panel", []):
        word = _words(c)
        side = "left" if "left" in word else "right" if "right" in word else None
        if side is None and rect(c):
            side = "left" if (rect(c)[0] + rect(c)[2]) / 2 < 0.5 else "right"
        if side and sides[side] is None:
            sides[side] = c
    for side, sign in (("left", -1), ("right", 1)):
        c = sides[side]
        x0, x1 = (-W / 2, -W / 2 + BOARD) if sign < 0 else (W / 2 - BOARD, W / 2)
        inferred = c is None or c.get("visibility") == "inferred"
        parts.append(_part(c, c["id"] if c else f"side_{side}", (c or {}).get("name") or f"{side.title()} side panel", "side_panel",
                           [x0, legs_h, -D / 2], [x1, H, front_z], estimated=inferred, assembly="carcass"))
        if inferred:
            notes.append(f"{side.title()} side panel inferred (not seen).")
    top = (kinds.get("top_panel") or [None])[0]
    parts.append(_part(top, top["id"] if top else "top_panel", (top or {}).get("name") or "Top panel", "top_panel",
                       [-W / 2 + BOARD, H - BOARD, -D / 2], [W / 2 - BOARD, H, inner_front],
                       estimated=top is None or top.get("visibility") == "inferred", assembly="carcass"))
    if crown is not None and crown_h > BOARD:  # the visible trim band across the top front (on evidence only)
        band = crown.get("kind") == "top_panel"  # the top board's front band: its own trim part, the band's finish
        located = bool(crown.get("box") or crown.get("quad"))
        parts.append(_part(crown if located and not band else None, "crown_trim" if band else crown["id"], "Crown trim" if band else crown.get("name") or "Crown trim", "crown_trim",
                           [-W / 2 + BOARD, H - crown_h, front_z - BOARD], [W / 2 - BOARD, H - (BOARD if crown_h > 2 * BOARD else 0), front_z], assembly="carcass",
                           material_from=crown["id"] if located else None, estimated=not located, evidence=crown["id"] if located else None))
    base = (kinds.get("base_panel") or [None])[0]
    base_y = plinth_h or legs_h
    parts.append(_part(base, base["id"] if base else "base_panel", (base or {}).get("name") or "Base panel", "base_panel",
                       [-W / 2 + BOARD, base_y, -D / 2], [W / 2 - BOARD, base_y + BOARD, inner_front],
                       estimated=base is None or base.get("visibility") == "inferred", assembly="carcass"))
    if plinth_h:
        parts.append(_part(plinth if plinth.get("box") or plinth.get("quad") else None, plinth["id"], plinth.get("name") or "Plinth", "plinth",
                           [-W / 2 + BOARD, 0, front_z - BOARD - setback], [W / 2 - BOARD, base_y, front_z - setback], assembly="carcass",
                           estimated=not (plinth.get("quad") or plinth.get("box"))))
    back = (kinds.get("back_panel") or [None])[0]
    parts.append(_part(back, back["id"] if back else "back_panel", (back or {}).get("name") or "Back panel", "back_panel",
                       [-W / 2 + BOARD, base_y + BOARD, -D / 2], [W / 2 - BOARD, H - BOARD, -D / 2 + BACK],
                       estimated=back is None or back.get("visibility") == "inferred", assembly="carcass"))

    # ---- the opening the fronts fill ----
    ox0, ox1 = -W / 2 + BOARD, W / 2 - BOARD
    oy0, oy1 = base_y + BOARD if not plinth_h else plinth_h, H - crown_h
    outcomes: dict[str, dict[str, Any]] = {}

    def outcome(cid: str, status: str, reason: str | None = None, **extra) -> None:
        outcomes[cid] = {"status": status, **({"reason": reason} if reason else {}), **extra}

    fronts: list[tuple[dict[str, Any], list[float]]] = []
    for c in comps:  # a front is a physical front part, or a logical door assembly (its frame and pane are placed in it)
        is_front = c.get("kind") in FRONT_KINDS and (c["id"] in logical or c in physical)
        if is_front and rect(c):
            fronts.append((c, rect(c)))
    roles = {c["id"]: accessory_role(c) for c in physical}
    # Sliding tracks (on evidence: a track the reading lists): the doors stand on the bottom one, hang under the top one.
    track_y = {"bottom": None, "top": None}
    for c in (c for c in physical if roles[c["id"]] == "track"):
        r = rect(c)
        if not n_tracks:
            outcome(c["id"], "unsupported", "a track with no sliding door on it")
            continue
        where = "top" if r and (r[1] + r[3]) / 2 < 0.5 else "bottom"
        if track_y[where] is not None:
            outcome(c["id"], "excluded", f"the {where} track is already built")
            continue
        y0t, y1t = (oy0, oy0 + TRACK_H) if where == "bottom" else (oy1 - TRACK_H, oy1)
        track_y[where] = c["id"]
        parts.append(_part(c, c["id"], c.get("name") or f"{where.title()} track", "track", [ox0, y0t, front_z - slide_zone], [ox1, y1t, front_z],
                           assembly="carcass"))
        outcome(c["id"], "reconstructed", f"{where} track along the opening, {n_tracks} running groove(s)")
    t_lo = oy0 + (TRACK_H + 0.001 if track_y["bottom"] else 0.0)
    t_hi = oy1 - (TRACK_H + 0.001 if track_y["top"] else 0.0)
    placed: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if sliders:
        got, note = _place_sliding(sliders, {c["id"]: rect(c) for c in sliders}, tracks, (ox0, ox1, t_lo, t_hi), front_z, W, H)
        placed.update(got)
        notes.append(note)
    others_z = front_z - behind
    seams: dict[tuple[str, str], float] = {}
    for c, r in fronts:  # neighbours side by side meet at the middle of the seam between them
        for o, q in fronts:
            if o is c or c["id"] in placed or o["id"] in placed or abs(q[0] - r[2]) > SNAP or min(r[3], q[3]) - max(r[1], q[1]) < 0.3 * (r[3] - r[1]):
                continue
            seams[(c["id"], "right")] = seams[(o["id"], "left")] = x_of((r[2] + q[0]) / 2)
    for c, r in fronts:
        if c["id"] in placed:
            continue
        # Edges meet the opening only when the photo puts them there (within SNAP_EDGE); an intentional gap, a shorter
        # door or an unequal width stays as measured. Full-height doors (measured) meet the top and bottom.
        tol_y = SNAP_FULL if full_height and c.get("kind") in ("door", "sliding_door") else SNAP_EDGE
        x0 = seams.get((c["id"], "left"), _snap(x_of(r[0]), [ox0, ox1], SNAP_EDGE * W))
        x1 = seams.get((c["id"], "right"), _snap(x_of(r[2]), [ox0, ox1], SNAP_EDGE * W))
        y1 = _snap(y_of(r[1]), [oy1], tol_y * H)
        y0 = _snap(y_of(r[3]), [oy0], tol_y * H)
        x0, x1 = max(min(x0, x1), ox0), min(max(x0, x1), ox1)
        y0, y1 = max(min(y0, y1), oy0), min(max(y0, y1), oy1)
        placed[c["id"]] = (np.array([x0 + 0.001, y0 + 0.001, others_z - DOOR]), np.array([x1 - 0.001, y1 - 0.001, others_z]))

    # ---- inside the carcass: the boards solved as one layout, and the compartments they bound ----
    board = {p["kind"]: p for p in parts if p["kind"] in ("base_panel", "top_panel", "back_panel")}
    iy0 = float(board["base_panel"]["hi"][1]) if "base_panel" in board else base_y + BOARD
    iy1 = float(board["top_panel"]["lo"][1]) if "top_panel" in board else H - BOARD
    iz0 = float(board["back_panel"]["hi"][2]) if "back_panel" in board else -D / 2 + BACK
    iz1 = inner_front - 0.005
    side_ids = {("left" if p["lo"][0] < 0 else "right"): p["id"] for p in parts if p["kind"] == "side_panel"}
    wall_ids = {**side_ids, "base": board.get("base_panel", {}).get("id"), "top": board.get("top_panel", {}).get("id")}
    observed = []
    for kind, orient in (("divider", "v"), ("shelf", "h")):
        for c in kinds.get(kind, []):
            r = rect(c)
            if not r:
                outcome(c["id"], "unsupported", "its position is not visible in the photo")
                continue
            observed.append({"id": c["id"], "orient": orient, "rect": [x_of(r[0]), y_of(r[3]), x_of(r[2]), y_of(r[1])], "spec": c})
    occluders = [[float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]), cid, (by_id.get(cid) or {}).get("kind")] for cid, (lo, hi) in placed.items()]
    solved = layout.solve(observed, (ox0, iy0, ox1, iy1), wall_ids, occluders, W, H, BOARD)
    notes += solved["notes"]
    pieces: dict[str, int] = {}
    for b in solved["boards"]:
        if b.wall:
            continue
        c = b.spec or {}
        origin = b.split_from or b.id
        pieces[origin] = pieces.get(origin, 0) + 1
        name = c.get("name") or origin
        if b.split_from:
            name = f"{name} ({pieces[origin]})"
        lo, hi = ([b.lo, b.a, iz0], [b.hi, b.b, iz1]) if b.orient == "v" else ([b.a, b.lo, iz0], [b.b, b.hi, iz1])
        parts.append(_part(c, b.id, name, "divider" if b.orient == "v" else "shelf", lo, hi, assembly="carcass",
                           estimated=b.evidence == "inferred", board=b.record()))
        how = {e["how"] for e in b.ends.values() if e}
        moved = next((r for r in solved["repaired"] if r["board"] == b.id and r["type"] == "relocated"), None)
        reason = ("moved off the drawers the reading put it through, onto the line its neighbours end on" if moved else
                  "cut where a divider passes through it" if "split" in how else
                  "an end hidden behind a front reaches the next support (inferred)" if "occluded" in how else
                  "an end reaches the nearest support (the photo shows it short of one)" if "extended" in how else None)
        prev = outcomes.get(origin)
        status = "approximate" if reason else "reconstructed"
        if b.evidence == "inferred" and not b.spec.get("box") and not b.spec.get("quad"):
            status, reason = "inferred", "implied by the boards that end on it (not listed by the reading)"
        if prev is None or status == "approximate":
            outcome(origin, status, reason or (prev or {}).get("reason"), parts=[*((prev or {}).get("parts") or []), b.id])
        else:
            prev.setdefault("parts", []).append(b.id)
    tree = layout.compartments(solved["boards"], (ox0, iy0, ox1, iy1), (iz0, iz1), board.get("back_panel", {}).get("id"))
    tol_x, tol_y = solved["tolerance"]["x"], solved["tolerance"]["y"]
    leaf_of: dict[str, dict[str, Any]] = {}

    # ---- drawers: each inside its compartment, the stack's seams shared, a box behind every front ----
    drawers = [c for c, _ in fronts if c.get("kind") == "drawer_front" and c["id"] in placed and c["id"] not in logical]
    stacks: dict[str, list[dict[str, Any]]] = {}
    for c in drawers:
        lo, hi = placed[c["id"]]
        leaf = layout.leaf_at(tree, float(lo[0] + hi[0]) / 2, float(lo[1] + hi[1]) / 2)
        if leaf is not None:
            leaf_of[c["id"]] = leaf
            stacks.setdefault(leaf["id"], []).append(c)
    for group in stacks.values():
        (lx0, ly0, _), (lx1, ly1, _) = leaf_of[group[0]["id"]]["bounds"]["lo"], leaf_of[group[0]["id"]]["bounds"]["hi"]
        group.sort(key=lambda c: placed[c["id"]][0][1])
        for c in group:
            lo, hi = placed[c["id"]]
            # An inset drawer's sides meet its compartment's boards where the photo puts them there; an overlay one
            # reaches at most half over a board (two neighbours meet on it), never into the next compartment.
            lo[0] = lx0 + 0.002 if abs(lo[0] - lx0) <= tol_x else max(lo[0], lx0 - BOARD / 2)
            hi[0] = lx1 - 0.002 if abs(hi[0] - lx1) <= tol_x else min(hi[0], lx1 + BOARD / 2)
            lo[1], hi[1] = max(lo[1], ly0 - BOARD / 2), min(hi[1], ly1 + BOARD / 2)
        for a, b in zip(group, group[1:]):
            alo, ahi = placed[a["id"]]
            blo, bhi = placed[b["id"]]
            if blo[1] - ahi[1] <= 0.03 * H:
                seam = float(ahi[1] + blo[1]) / 2
                ahi[1], blo[1] = seam - 0.001, seam + 0.001
        first, last = placed[group[0]["id"]], placed[group[-1]["id"]]
        if abs(first[0][1] - ly0) <= SNAP_EDGE * H:
            first[0][1] = ly0 + 0.002
        if abs(last[1][1] - ly1) <= SNAP_EDGE * H:
            last[1][1] = ly1 - 0.002

    for c, r in fronts:
        lo, hi = placed[c["id"]]
        kind = c.get("kind") or "door"
        children = [k for k in physical if k.get("assembly") == c["id"]]
        if c["id"] in logical and children:
            frame = next((k for k in children if k.get("kind") == "door_frame" or k.get("geometry") == "frame"), None)
            panes = [k for k in children if k.get("kind") in ("mirror", "glass") or k.get("geometry") == "pane"]
            opening = None
            frameless = False
            if panes and rect(panes[0]):
                pr, fr = rect(panes[0]), r
                fx = lambda u: lo[0] + (u - fr[0]) / max(fr[2] - fr[0], 1e-6) * (hi[0] - lo[0])  # noqa: E731
                fy = lambda v: hi[1] - (v - fr[1]) / max(fr[3] - fr[1], 1e-6) * (hi[1] - lo[1])  # noqa: E731
                # The frame's four borders as the photo shows them (the pane's corners inside the door's), each at
                # least what can be built; a measured border (a correction, the reading's design) wins.
                measured = [fx(pr[0]) - lo[0], fy(pr[3]) - lo[1], hi[0] - fx(pr[2]), hi[1] - fy(pr[1])]
                fb = trim(design, "frameBorder")
                said = (frame or {}).get("border") or (fb["width"] * (hi[0] - lo[0]) if fb and fb.get("width") else None)
                if said:
                    measured = [said] * 4
                frameless = (fb is not None and fb["type"] in ("none", "frameless")) or max(measured) < MIN_FRAME
                b = [max(m, MIN_FRAME) for m in measured]
                opening = [lo[0] + b[0], lo[1] + b[1], hi[0] - b[2], hi[1] - b[3]]
            frame_spec = frame or c
            if frameless:  # the mirror reaches the door's edge: a backing panel behind it carries it, no visible frame
                parts.append(_part(frame_spec, frame["id"] if frame else f"{c['id']}_frame", (frame or {}).get("name") or f"{c.get('name') or c['id']} backing",
                                   "door_frame", lo, [hi[0], hi[1], hi[2] - PANE], geometry="panel", assembly=c["id"], mover_of=c["id"], frameless=True))
                parts.append(_part(panes[0], panes[0]["id"], panes[0].get("name") or "Mirror", panes[0].get("kind") or "mirror",
                                   [lo[0] + 0.001, lo[1] + 0.001, hi[2] - PANE + 0.0005], [hi[0] - 0.001, hi[1] - 0.001, hi[2]], geometry="pane", assembly=c["id"]))
                outcome(c["id"], "reconstructed")
                continue
            parts.append(_part(frame_spec, frame["id"] if frame else f"{c['id']}_frame", (frame or {}).get("name") or f"{c.get('name') or c['id']} frame",
                               "door_frame", lo, hi, geometry="frame" if opening else "panel", opening=opening, assembly=c["id"],
                               mouldings=(frame or {}).get("mouldings") or [], mover_of=c["id"]))
            for pane in panes:
                if not opening:
                    break
                ox_0, oy_0, ox_1, oy_1 = opening
                mid = (lo[2] + hi[2]) / 2
                parts.append(_part(pane, pane["id"], pane.get("name") or "Mirror", pane.get("kind") or "mirror",
                                   [ox_0, oy_0, mid - PANE / 2], [ox_1, oy_1, mid + PANE / 2], geometry="pane", assembly=c["id"]))
                break  # one pane fills one opening; a second listed pane is the same glass seen twice
            outcome(c["id"], "reconstructed")
        else:
            extra = {"track": tracks[c["id"]]} if c["id"] in tracks else {}
            parts.append(_part(c, c["id"], c.get("name") or c["id"], kind, lo, hi, mouldings=c.get("mouldings") or [], mover_of=c["id"],
                               assembly=c.get("assembly"), compartment=(leaf_of.get(c["id"]) or {}).get("id"), **extra))
            outcome(c["id"], "reconstructed", f"in compartment {leaf_of[c['id']]['id']}" if c["id"] in leaf_of else None)
    hosts = {p["id"]: p for p in parts}
    for c in drawers:
        leaf = leaf_of.get(c["id"])
        front = hosts.get(c["id"])
        if leaf is None or front is None:
            continue
        lo, hi = front["lo"], front["hi"]
        (lx0, ly0, _), (lx1, ly1, _) = leaf["bounds"]["lo"], leaf["bounds"]["hi"]
        runner = RUNNER if min(hi[0], lx1) - max(lo[0], lx0) > 0.25 else RUNNER / 2
        bx0, bx1 = max(lo[0], lx0) + runner, min(hi[0], lx1) - runner
        by0 = max(lo[1] + 0.015, ly0 + 0.005)
        by1 = min(hi[1] - 0.015, ly1 - 0.005, by0 + 0.8 * (hi[1] - lo[1]))
        bz1 = float(lo[2])
        bz0 = max(iz0 + DRAWER_CLEAR, bz1 - DRAWER_DEPTH)
        if bx1 - bx0 < 0.06 or by1 - by0 < 0.04 or bz1 - bz0 < 0.1:
            notes.append(f"{c.get('name') or c['id']}: no room for a drawer box behind it.")
            continue
        parts.append(_part(None, f"{c['id']}_box", f"{c.get('name') or c['id']} box", "drawer_box", [bx0, by0, bz0], [bx1, by1, bz1],
                           geometry="drawer_box", host=c["id"], estimated=True, walls=DRAWER_WALL, compartment=leaf["id"]))
        front["travel_max"] = round(0.85 * (bz1 - bz0), 4)

    # ---- hardware: on its owner's mounting surface, sized from the photo, its depth by type ----
    hosts = {p["id"]: p for p in parts}

    def mount_of(owner: str | None) -> dict[str, Any] | None:
        """The physical part a handle mounts on: the part itself, or the moving part of a logical assembly (a mirrored
        door's frame)."""
        if not owner:
            return None
        return hosts.get(owner) or next((p for p in parts if p.get("mover_of") == owner), None)

    for c in kinds.get("handle", []) + kinds.get("knob", []):
        r = rect(c)
        if not r:
            notes.append(f"{c.get('name') or 'A handle'}: its position is not visible in the photo, so it is not built.")
            outcome(c["id"], "unsupported", "its position is not visible in the photo")
            continue
        cx, cy = x_of((r[0] + r[2]) / 2), y_of((r[1] + r[3]) / 2)
        on = lambda p: p["lo"][0] - 0.01 <= cx <= p["hi"][0] + 0.01 and p["lo"][1] - 0.01 <= cy <= p["hi"][1] + 0.01  # noqa: E731
        # Owner: the reading's (its assembly or relation), resolved to a physical mounting part, when the handle lies
        # on it; else the front it lies on (a relation to the neighbouring door is the reading's slip); lying on no
        # front at all (its box slightly misplaced), it goes onto the owner the reading names, keeping its size.
        said = next((m for t in [c.get("assembly"), *[x.get("target") for x in c.get("relations") or []]] if (m := mount_of(t)) is not None), None)
        lies_on = next((p for p in parts if p.get("mover_of") and on(p)), None)
        hw = hardware_of(c, r, W, H)
        status, reason = "reconstructed", None
        if said is not None and not on(said) and lies_on is not None:
            host = lies_on
            status, reason = "approximate", f"on {lies_on['id']}, where the photo shows it (the reading named {said['id']})"
        elif said is not None and not on(said):
            host = said
            dx = float(host["lo"][0] + host["hi"][0]) / 2 - cx if not host["lo"][0] <= cx <= host["hi"][0] else 0.0
            dy = float(host["lo"][1] + host["hi"][1]) / 2 - cy if not host["lo"][1] <= cy <= host["hi"][1] else 0.0
            hw.update(x0=hw["x0"] + dx, x1=hw["x1"] + dx, y0=hw["y0"] + dy, y1=hw["y1"] + dy)
            for a, (k0, k1) in ((0, ("x0", "x1")), (1, ("y0", "y1"))):
                room = 0.9 * float(host["hi"][a] - host["lo"][a])
                if hw[k1] - hw[k0] > room:
                    m = (hw[k0] + hw[k1]) / 2
                    hw[k0], hw[k1] = m - room / 2, m + room / 2
            hw["length"] = round(max(hw["x1"] - hw["x0"], hw["y1"] - hw["y0"]), 4) if hw["type"] == "bar" else hw["length"]
            status, reason = "approximate", "placed on its own front (the photo's position lay off it)"
        else:
            host = said if said is not None else lies_on
        z0 = host["hi"][2] if host else front_z
        if hw["type"] == "recessed":
            lo, hi = [hw["x0"], hw["y0"], z0 - 0.008], [hw["x1"], hw["y1"], z0]
        else:
            lo, hi = [hw["x0"], hw["y0"], z0], [hw["x1"], hw["y1"], z0 + hw["standoff"] + hw["diameter"] / 2]
        parts.append(_part(c, c["id"], c.get("name") or "Handle", c.get("kind") or "handle", lo, hi, geometry="hardware", hardware=hw,
                           host=host["id"] if host else None, assembly=(host or {}).get("assembly") or (host or {}).get("mover_of"),
                           estimated=False))
        outcome(c["id"], status, reason)

    # ---- accessories in their compartments: hanging rails, lighting, legs ----
    leaf_list = layout.leaves(tree)
    for c in (c for c in physical if roles[c["id"]] == "hanging_rail"):
        r = rect(c)
        if not r:
            outcome(c["id"], "unsupported", "its position is not visible in the photo")
            continue
        rx0, rx1, ry = x_of(r[0]), x_of(r[2]), y_of((r[1] + r[3]) / 2)

        def fit(leaf):
            (lx0, ly0, _), (lx1, ly1, _) = leaf["bounds"]["lo"], leaf["bounds"]["hi"]
            inside = ly0 - tol_y / 2 <= ry <= ly1 + tol_y / 2
            share = max(0.0, min(rx1, lx1) - max(rx0, lx0)) / max(rx1 - rx0, 1e-6)
            return (inside, share + 0.25 * (abs(rx0 - lx0) <= tol_x) + 0.25 * (abs(rx1 - lx1) <= tol_x))

        leaf = max(leaf_list, key=fit)
        (lx0, ly0, _), (lx1, ly1, _) = leaf["bounds"]["lo"], leaf["bounds"]["hi"]
        y = float(np.clip(ry, ly0 + 0.05, ly1 - RAIL_CUP - 0.01))
        zc = (iz0 + iz1) / 2
        parts.append(_part(c, c["id"], c.get("name") or "Hanging rail", "hanging_rail", [lx0, y - RAIL_CUP, zc - RAIL_CUP], [lx1, y + RAIL_CUP, zc + RAIL_CUP],
                           geometry="rail", radius=RAIL_R, assembly="carcass", compartment=leaf["id"]))
        matched = abs(rx0 - lx0) <= tol_x and abs(rx1 - lx1) <= tol_x
        hidden = layout._occluded(layout.Board("r", "h", ry, rx0, rx1, 0, (0, 0, 0)), "b", occluders, tol_x) or \
            layout._occluded(layout.Board("r", "h", ry, rx0, rx1, 0, (0, 0, 0)), "a", occluders, tol_x)
        outcome(c["id"], "reconstructed" if matched else "approximate",
                None if matched else "an end hidden behind a front: it runs to its compartment's side (inferred)" if hidden else "it runs between its compartment's sides",
                compartment=leaf["id"])
        leaf_of[c["id"]] = leaf
    boards = solved["boards"]
    for c in (c for c in physical if roles[c["id"]] == "led_strip"):
        r = rect(c)
        if not r:
            outcome(c["id"], "unsupported", "its position is not visible in the photo")
            continue
        x0m, x1m, y0m, y1m = x_of(r[0]), x_of(r[2]), y_of(r[3]), y_of(r[1])
        glow = c.get("lightColor") or LED_COLOUR
        if (y1m - y0m) >= (x1m - x0m):
            # A vertical strip: along the front edge of the board it lights from (a divider or a side), in the gap
            # between the boards and the fronts.
            cx = (x0m + x1m) / 2
            near = [b for b in boards if b.orient == "v" and min(b.b, y1m) - max(b.a, y0m) > 0]
            if not near:
                outcome(c["id"], "unsupported", "no board to mount it on")
                continue
            v = min(near, key=lambda b: abs(b.pos - cx))
            ya, yb = max(y0m, v.a), min(y1m, v.b)
            xc = v.pos if not v.wall else (v.hi + LED_W / 2 if v.id == "wall_left" else v.lo - LED_W / 2)
            lo, hi = [xc - LED_W / 3, ya, iz1 + 0.0005], [xc + LED_W / 3, yb, iz1 + 0.0045]
            on_board = v.part or v.id
        else:
            # A horizontal strip: under the front edge of the board above it (a shelf, the top).
            cy = (y0m + y1m) / 2
            above = [b for b in boards if b.orient == "h" and b.lo >= cy - 0.03 and min(b.b, x1m) - max(b.a, x0m) > 0 and b.id != "wall_base"]
            if not above:
                outcome(c["id"], "unsupported", "no board above it to mount it under")
                continue
            h = min(above, key=lambda b: b.lo - cy)
            xa, xb = max(x0m, h.a), min(x1m, h.b)
            if xb - xa >= 0.7 * (h.b - h.a):
                xa, xb = h.a, h.b
            lo, hi = [xa + 0.002, h.lo - LED_T, iz1 - 0.008 - LED_W], [xb - 0.002, h.lo, iz1 - 0.008]
            on_board = h.part or h.id
        if hi[0] - lo[0] < 0.004 or hi[1] - lo[1] < 0.004:
            outcome(c["id"], "unsupported", "too short where it can be mounted")
            continue
        parts.append(_part(c, c["id"], c.get("name") or "LED strip", "led_strip", lo, hi, geometry="led", emissive=glow, assembly="carcass", mounted_on=on_board))
        outcome(c["id"], "approximate", "integrated light strip on its board (wiring and power are not specified)")
        leaf = layout.leaf_at(tree, (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)
        if leaf is not None:
            leaf_of[c["id"]] = leaf
    for c in legs:
        r = rect(c)
        cx = x_of((r[0] + r[2]) / 2)
        s = float(np.clip((r[2] - r[0]) * W, 0.025, 0.08))
        cx = float(np.clip(cx, -W / 2 + s / 2, W / 2 - s / 2))
        round_ = bool(re.search(r"\b(round|turned|tapered|cylindr)", f"{_words(c)} {c.get('shape') or ''}".lower()))
        geometry = "post_round" if round_ else "panel"
        parts.append(_part(c, c["id"], c.get("name") or "Leg", "leg", [cx - s / 2, 0, front_z - s - 0.01], [cx + s / 2, legs_h, front_z - 0.01], geometry=geometry, assembly="carcass"))
        parts.append(_part(None, f"{c['id']}_back", f"{c.get('name') or 'Leg'} (back)", "leg", [cx - s / 2, 0, -D / 2 + 0.01], [cx + s / 2, legs_h, -D / 2 + 0.01 + s],
                           geometry=geometry, assembly="carcass", estimated=True, material_from=c["id"]))
        outcome(c["id"], "reconstructed", "the carcass stands on it; its pair at the back is inferred")

    # ---- anything else listed and physical that has not been placed ----
    done = {p["id"] for p in parts}
    for c in physical:
        if c["id"] in done or c["id"] in outcomes or c.get("kind") in CARCASS_KINDS | HARDWARE | INSIDE_KINDS or (c.get("assembly") in logical and c.get("kind") in ("door_frame", "mirror", "glass")):
            continue
        r = rect(c)
        if r and c.get("kind") not in FRONT_KINDS:
            role = roles.get(c["id"])
            why = "brackets are part of the rail they carry" if role == "bracket" else "its role in the structure is unclear"
            notes.append(f"{c.get('name')}: not placed ({why}).")
            outcome(c["id"], "unsupported", why)
    for p in parts:
        if p["kind"] in CARCASS_KINDS and p.get("spec") and p["spec"].get("id") not in outcomes:
            outcome(p["spec"]["id"], "inferred" if p["estimated"] else "reconstructed")
    roles_of = {p["id"]: ("hanging_rail" if p["kind"] == "hanging_rail" else p["kind"]) for p in parts}
    for pid, leaf in leaf_of.items():
        leaf["contents"].append(pid)
    covered: dict[str, list[str]] = {}
    for leaf in leaf_list:
        (lx0, ly0, _), (lx1, ly1, _) = leaf["bounds"]["lo"], leaf["bounds"]["hi"]
        area = max((lx1 - lx0) * (ly1 - ly0), 1e-9)
        for cid, (lo, hi) in placed.items():
            if (by_id.get(cid) or {}).get("kind") in ("door", "sliding_door"):
                share = max(0.0, min(hi[0], lx1) - max(lo[0], lx0)) * max(0.0, min(hi[1], ly1) - max(lo[1], ly0)) / area
                if share >= 0.5:
                    covered.setdefault(leaf["id"], []).append(cid)
    layout.classify(tree, roles_of, covered)
    return {"parts": parts, "assemblies": [{"id": "carcass", "name": "Carcass", "kind": "carcass"}, *assemblies], "notes": notes, "frontPlane": quad,
            "layout": {"version": 1, "boards": [b.record() for b in boards], "relations": solved["relations"], "compartments": tree,
                       "tolerance": solved["tolerance"], "tracks": {"count": n_tracks, "doors": tracks}},
            "outcomes": outcomes}


# Depth by role for pieces that are not a carcass (tables, beds, chairs…).
_DEPTH = {"tabletop": "full", "seat": "full", "headboard": "back", "footboard": "front", "backrest": "back", "leg": "post", "rail": "front",
          "armrest": "full", "shelf": "full", "door": "front", "drawer_front": "front", "handle": "proud", "knob": "proud"}


def _loose(physical: list[dict[str, Any]], rect, W: float, H: float, D: float) -> list[dict[str, Any]]:
    """Parts of a non-carcass piece: each at its front rectangle, with its role's depth and the board thickness for
    flat parts (a headboard is a board at the back, not as deep as its photographed rectangle)."""
    out = []
    for c in physical:
        r = rect(c)
        if not r:
            continue
        x0, x1 = -W / 2 + r[0] * W, -W / 2 + r[2] * W
        y0, y1 = H - r[3] * H, H - r[1] * H
        role = _DEPTH.get(c.get("kind") or "", "full")
        if role == "back":
            z0, z1 = -D / 2, -D / 2 + BOARD * 2
        elif role == "front":
            z0, z1 = D / 2 - BOARD, D / 2
        elif role == "post":
            side = max(min(x1 - x0, D / 4), BOARD * 2)
            z0, z1 = D / 2 - side, D / 2
        elif role == "proud":
            z0, z1 = D / 2, D / 2 + HANDLE_PROUD
        else:
            z0, z1 = -D / 2, D / 2
            if (c.get("kind") in ("tabletop", "shelf")) and y1 - y0 > 0.06:
                y0 = y1 - max(BOARD * 2, 0.025)  # a top is a board, however tall its photographed edge looks
        out.append(_part(c, c["id"], c.get("name") or c["id"], c.get("kind") or "other", [x0, y0, z0], [x1, y1, z1], mouldings=c.get("mouldings") or [],
                         mover_of=c["id"] if (c.get("motion") or {}).get("type") not in (None, "none") else None))
    # A full-depth part never runs through a board on its front or back (a bed frame and its footboard, a pedestal and
    # its drawer front): it stops at that board.
    for a in out:
        if _DEPTH.get(a["kind"], "full") != "full":
            continue
        for b in out:
            role = _DEPTH.get(b["kind"], "full")
            if b is a or role not in ("front", "back"):
                continue
            ox = min(a["hi"][0], b["hi"][0]) - max(a["lo"][0], b["lo"][0])
            oy = min(a["hi"][1], b["hi"][1]) - max(a["lo"][1], b["lo"][1])
            if ox > 0.3 * (b["hi"][0] - b["lo"][0]) and oy > 0.3 * (b["hi"][1] - b["lo"][1]):
                if role == "front":
                    a["hi"][2] = min(a["hi"][2], b["lo"][2])
                else:
                    a["lo"][2] = max(a["lo"][2], b["hi"][2])
    # legs seen at the front stand at the back too (a table's four legs): mirrored where the reading lists none there
    legs = [p for p in out if p["kind"] == "leg"]
    if legs and not any(p["lo"][2] < 0 for p in legs):
        for p in list(legs):
            back = dict(p)
            back.update(id=f"{p['id']}_back", name=f"{p['name']} (back)", estimated=True,
                        lo=np.array([p["lo"][0], p["lo"][1], -p["hi"][2]]), hi=np.array([p["hi"][0], p["hi"][1], -p["lo"][2]]))
            out.append(back)
    return out


# Hardware depth by type when the photo cannot show it (configurable defaults, always marked estimated): the grip's
# distance from the door and its thickness.
HARDWARE_DEFAULTS = {"bar": {"standoff": 0.032, "diameter": 0.016}, "knob": {"standoff": 0.022, "diameter": 0.03}, "recessed": {"standoff": 0.0, "diameter": 0.0}}
MIN_RELIABLE_PX = 6  # a cross-section narrower than this in the photo is blur, not a measurement


def hardware_of(c: dict[str, Any], r: list[float], W: float, H: float) -> dict[str, Any]:
    """The handle's physical shape from its perspective-corrected rectangle: type and orientation (the reading's, else
    the rectangle's aspect), length from its long side, thickness measured only when the photo resolves it, depth by
    type. Every value says whether it was measured or estimated."""
    w, h = (r[2] - r[0]) * W, (r[3] - r[1]) * H
    m = c.get("measured") or {}
    declared = str(c.get("hardwareType") or "").lower()
    orientation = m.get("orientation") or ("vertical" if h >= w else "horizontal")
    if declared in ("knob", "round_knob") or (not declared and (orientation == "knob" or max(w, h) / max(min(w, h), 1e-6) < 1.8)):
        kind = "knob"
    elif declared in ("recessed", "integrated_edge", "edge"):
        kind = "recessed"
    else:
        kind = "bar"
    if kind == "bar" and orientation == "knob":
        orientation = "vertical" if h >= w else "horizontal"
    d = HARDWARE_DEFAULTS[kind]
    short_px = m.get("shortPx")
    measured_thick = bool(short_px and short_px >= MIN_RELIABLE_PX)
    cx, cy = -W / 2 + (r[0] + r[2]) / 2 * W, H - (r[1] + r[3]) / 2 * H
    if kind == "bar":
        length = h if orientation == "vertical" else w
        dia = float(np.clip(min(w, h), 0.008, 0.04)) if measured_thick else d["diameter"]
        half = (dia / 2, length / 2) if orientation == "vertical" else (length / 2, dia / 2)
    elif kind == "knob":
        dia = float(np.clip(max(w, h), 0.015, 0.08))
        half = (dia / 2, dia / 2)
    else:
        dia, half = 0.0, (w / 2, h / 2)
    return {"type": kind, "orientation": orientation if kind != "knob" else "none", "length": round(2 * max(half), 4), "diameter": round(dia, 4),
            "standoff": d["standoff"], "mounts": 2 if kind == "bar" and 2 * max(half) > 0.08 else 1,
            "profile": "rect" if "rect" in declared or "square" in str(c.get("shape") or "").lower() else "round",
            "x0": cx - half[0], "x1": cx + half[0], "y0": cy - half[1], "y1": cy + half[1],
            "estimated": {"length": not (c.get("quad") or m), "thickness": not measured_thick, "depth": True}}


def stable_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
