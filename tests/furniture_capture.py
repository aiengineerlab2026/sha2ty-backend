"""Synthetic room-mode captures of a sofa, a chair, a table and a bed, as the browser sends them (frontend
captureViews with `room`: the perspective with component numbers, the front, side and top elevations with their
named sizes, the schedule with roles): boxes drawn orthographically, the sizes projected the same way, so a page's
layout is tested on each family's real silhouette."""

from __future__ import annotations

import copy
import io
import math

from PIL import Image, ImageDraw

from tests.test_request_report import load

LONG = 1400
DIRS = {"main": (0.82, 0.62, 1.2), "front": (0.0, 0.0, 1.0), "side": (1.0, 0.0, 0.0), "top": (0.0, 1.0, 0.0001)}
TITLES = {"main": ("Perspective — component numbers", "منظور — أرقام المكونات"), "front": ("Front elevation", "المسقط الأمامي"),
          "side": ("Side elevation", "المسقط الجانبي"), "top": ("Top view", "المسقط العلوي")}
WOOD, FABRIC = "#8a5a2b", "#c9b48f"


def _p(id_, name, role, box, color=WOOD):
    return {"id": id_, "name": name, "role": role, "box": box, "color": color}


def _legs(w, d, side, h, inset=3):
    return [_p(f"leg_{i}", "Leg", "leg", (x, 0, z, x + side, h, z + side))
            for i, (x, z) in enumerate([(inset, inset), (w - inset - side, inset), (inset, d - inset - side), (w - inset - side, d - inset - side)])]


FAMILIES = {
    "sofa": ("Three seater sofa", [*_legs(200, 90, 5, 12), _p("frame", "Base frame", "frame", (0, 12, 0, 200, 30, 90)),
                                   _p("cushion_1", "Seat cushion", "cushion", (20, 30, 18, 100, 45, 88), FABRIC), _p("cushion_2", "Seat cushion", "cushion", (100, 30, 18, 180, 45, 88), FABRIC),
                                   _p("arm_l", "Left armrest", "armrest", (0, 30, 0, 20, 64, 90), FABRIC), _p("arm_r", "Right armrest", "armrest", (180, 30, 0, 200, 64, 90), FABRIC),
                                   _p("back", "Backrest", "backrest", (20, 30, 0, 180, 85, 18), FABRIC)]),
    "chair": ("Dining chair", [*_legs(48, 50, 4, 45, 1), _p("seat", "Seat", "seat", (0, 45, 0, 48, 49, 50)),
                               _p("cushion", "Seat cushion", "cushion", (2, 49, 6, 46, 53, 48), FABRIC), _p("back", "Backrest", "backrest", (0, 49, 0, 48, 92, 4))]),
    "table": ("Dining table", [*_legs(160, 90, 6, 72, 2), _p("apron_f", "Front apron", "apron", (8, 62, 3, 152, 72, 5)), _p("apron_b", "Back apron", "apron", (8, 62, 85, 152, 72, 87)),
                               _p("top", "Tabletop", "tabletop", (0, 72, 0, 160, 75, 90))]),
    "bed": ("Double bed", [*_legs(170, 210, 6, 15, 0), _p("rail_l", "Left side rail", "side_rail", (0, 15, 6, 5, 35, 204)), _p("rail_r", "Right side rail", "side_rail", (165, 15, 6, 170, 35, 204)),
                           _p("slats", "Slats", "slats", (5, 30, 6, 165, 32, 204)), _p("head", "Headboard", "headboard", (0, 0, 0, 170, 110, 6)),
                           _p("foot", "Footboard", "footboard", (0, 0, 204, 170, 45, 210))]),
}
BOARD_ROLES = {"tabletop", "apron", "side_rail", "slats", "headboard", "footboard", "seat"}


def _basis(d):
    n = math.sqrt(sum(x * x for x in d))
    d = tuple(x / n for x in d)
    up = (0.0, 1.0, 0.0)
    r = (up[1] * d[2] - up[2] * d[1], up[2] * d[0] - up[0] * d[2], up[0] * d[1] - up[1] * d[0])
    rn = math.sqrt(sum(x * x for x in r))
    r = tuple(x / rn for x in r)
    u = (d[1] * r[2] - d[2] * r[1], d[2] * r[0] - d[0] * r[2], d[0] * r[1] - d[1] * r[0])
    return d, r, u


def _view(key, parts):
    """(the picture, a function from world cm to its pixels)."""
    d, r, u = _basis(DIRS[key])
    proj = lambda p: (sum(a * b for a, b in zip(p, r)), -sum(a * b for a, b in zip(p, u)))  # noqa: E731
    corners = lambda b: [(x, y, z) for x in (b[0], b[3]) for y in (b[1], b[4]) for z in (b[2], b[5])]  # noqa: E731
    pts = [proj(c) for p in parts for c in corners(p["box"])]
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
    s = 0.9 * LONG / max(x1 - x0, y1 - y0)
    w, h = int((x1 - x0) * s / 0.9) + 1, int((y1 - y0) * s / 0.9) + 1
    ox, oy = (w - (x1 - x0) * s) / 2 - x0 * s, (h - (y1 - y0) * s) / 2 - y0 * s
    px = lambda p: (proj(p)[0] * s + ox, proj(p)[1] * s + oy)  # noqa: E731
    im = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(im)
    for part in sorted(parts, key=lambda p: sum(((p["box"][i] + p["box"][i + 3]) / 2) * d[i] for i in range(3))):
        b = part["box"]
        faces = [((0, 1, 2), 3, (1, 2)), ((0, 1, 2), 0, (1, 2)), ((0, 1, 2), 4, (0, 2)), ((0, 1, 2), 1, (0, 2)), ((0, 1, 2), 5, (0, 1)), ((0, 1, 2), 2, (0, 1))]
        for _, at, (i, j) in faces:
            normal = [0.0, 0.0, 0.0]
            normal[at % 3] = 1.0 if at >= 3 else -1.0
            if sum(a * c for a, c in zip(normal, d)) <= 1e-6:
                continue
            quad = []
            for a, c in ((0, 0), (1, 0), (1, 1), (0, 1)):
                q = [0.0, 0.0, 0.0]
                q[at % 3] = b[at]
                q[i] = b[i + 3] if a else b[i]
                q[j] = b[j + 3] if c else b[j]
                quad.append(px(tuple(q)))
            shade = 1.0 if at % 3 == 1 else 0.85 if at % 3 == 2 else 0.72
            colour = tuple(int(int(part["color"][k:k + 2], 16) * shade) for k in (1, 3, 5))
            draw.polygon(quad, fill=colour, outline=(31, 42, 61))
    out = io.BytesIO()
    im.save(out, "PNG")
    return out.getvalue(), px, (w, h)


def _drawn(dim, edges, px, size):
    """The size projected as the capture draws it: along the edge on its chain's side, n away from the centre."""
    projected = [(px(a), px(b)) for a, b in edges]
    pick = {"x:bottom": lambda e: (e[0][1] + e[1][1]), "y:left": lambda e: -(e[0][0] + e[1][0]), "y:right": lambda e: (e[0][0] + e[1][0])}.get(dim["chain"], lambda e: 0)
    a, b = max(projected, key=pick)
    length = math.dist(a, b) or 1
    n = [-(b[1] - a[1]) / length, (b[0] - a[0]) / length]
    mx, my = (a[0] + b[0]) / 2 - size[0] / 2, (a[1] + b[1]) / 2 - size[1] / 2
    if n[0] * mx + n[1] * my < 0:
        n = [-n[0], -n[1]]
    return {**dim, "a": list(a), "b": list(b), "n": n, "visible": True}


def _rows(parts):
    rows, seen = [], {}
    for p in parts:
        x0, y0, z0, x1, y1, z1 = p["box"]
        w, h, d = x1 - x0, y1 - y0, z1 - z0
        role = p["role"]
        if role == "leg":
            kind, dims = "leg", {"length": h, "cross_a": w, "cross_b": d}
        elif role in BOARD_ROLES:
            t = min(w, h, d)
            long, wide = sorted((w, h, d))[2], sorted((w, h, d))[1]
            kind, dims = "board", {"length": long, "width": wide, "thickness": t * 10}
        elif role == "frame":
            kind, dims = "assembly", {"width": w, "height": h, "depth": d}
        else:
            kind, dims = "upholstery", {"width": w, "height": h, "depth": d}
        key = (role, kind, tuple(sorted(dims.items())), p["name"] if role == "armrest" else "")
        if key in seen:
            seen[key]["quantity"] += 1
            seen[key]["ids"].append(p["id"])
            continue
        row = {"ref": f"P{len(rows) + 1}", "ids": [p["id"]], "name": p["name"], "name_ar": p["name"], "kind": kind, "quantity": 1, "dims": dims,
               "verify": kind == "assembly", "envelope": kind == "assembly", "group": "legs" if kind == "leg" else "structure", "role": role, "label": p["name"],
               "label_ar": {"leg": "رجل", "frame": "هيكل القاعدة", "cushion": "وسادة", "armrest": "مسند الذراع", "backrest": "الظهر", "seat": "المقعد",
                            "tabletop": "سطح الطاولة", "apron": "حزام", "side_rail": "جانب السرير", "slats": "شرائح", "headboard": "لوح الرأس", "footboard": "لوح القدم"}[role]}
        seen[key] = row
        rows.append(row)
    return rows


def capture(family: str, *, lang_title: str | None = None):
    """(task, inputs) for build/room_pdf, as a room piece with its room-mode capture."""
    title, parts = FAMILIES[family]
    rows = _rows(parts)
    ref_of = {i: r["ref"] for r in rows for i in r["ids"]}
    by_role = lambda role: [p for p in parts if p["role"] == role]  # noqa: E731
    xs = [p["box"][i] for p in parts for i in (0, 3)]
    ys = [p["box"][i] for p in parts for i in (1, 4)]
    zs = [p["box"][i] for p in parts for i in (2, 5)]
    W, H, D = max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)
    images, views = {}, []
    for key in ("main", "front", "side", "top"):
        if key == "top" and family == "chair":
            continue
        png, px, size = _view(key, parts)
        dims = []
        near = max(zs) if key == "front" else max(xs)
        at = (lambda x, y: (x, y, near)) if key == "front" else (lambda x, y: (near, y, x))
        hx = (0, 3) if key == "front" else (2, 5)

        def vertical(id_, p, what, label, y0, y1, value, unit, chain, rank, xs_=None):
            cand = xs_ or [p["box"][hx[0]], p["box"][hx[1]]]
            dims.append(_drawn({"id": id_, "ref": ref_of[p["id"]], "label": label, "value": value, "unit": unit, "priority": 1, "chain": chain, "rank": rank,
                                "placement": "outside", "what": what, "part": p["id"]}, [(at(x, y0), at(x, y1)) for x in cand], px, size))
        if key == "main":
            for row in rows:
                p = next(q for q in parts if q["id"] == row["ids"][0])
                c = tuple((p["box"][i] + p["box"][i + 3]) / 2 for i in range(3))
                dims.append(_drawn({"id": f"marker:{row['ref']}", "ref": row["ref"], "label": "width", "value": 0, "unit": "cm", "marker": True, "priority": 3,
                                    "chain": "inside", "rank": 0, "placement": "inside", "part": p["id"]}, [(c, (c[0] + 0.15, c[1], c[2]))], px, size))
        elif key == "top":
            dims.append(_drawn({"id": "overall:0", "ref": None, "label": "width", "value": W, "unit": "cm", "priority": 1, "chain": "x:bottom", "rank": 9, "placement": "outside"},
                               [((min(xs), max(ys), z), (max(xs), max(ys), z)) for z in (min(zs), max(zs))], px, size))
            dims.append(_drawn({"id": "overall:2", "ref": None, "label": "depth", "value": D, "unit": "cm", "priority": 1, "chain": "y:right", "rank": 9, "placement": "outside"},
                               [((x, max(ys), min(zs)), (x, max(ys), max(zs))) for x in (min(xs), max(xs))], px, size))
        else:
            lo, hi = (min(xs), max(xs)) if key == "front" else (min(zs), max(zs))
            dims.append(_drawn({"id": f"overall:{0 if key == 'front' else 2}", "ref": None, "label": "width" if key == "front" else "depth", "value": hi - lo, "unit": "cm",
                                "priority": 1, "chain": "x:bottom", "rank": 9, "placement": "outside"}, [(at(lo, 0), at(hi, 0))], px, size))
            dims.append(_drawn({"id": "overall:1", "ref": None, "label": "height", "value": H, "unit": "cm", "priority": 1, "chain": "y:right", "rank": 9, "placement": "outside"},
                               [(at(x, 0), at(x, H)) for x in (lo, hi)], px, size))
            seat = (by_role("cushion") or by_role("seat"))
            if seat and family in ("sofa", "chair"):
                top_ = max(seat, key=lambda p: p["box"][4])
                vertical("seat_height", top_, "seat_height", "seat_height", 0, top_["box"][4], top_["box"][4], "cm", "y:left", 0)
            if by_role("armrest"):
                arm = by_role("armrest")[0]
                vertical(f"{arm['id']}:arm_height", arm, "arm_height", "height", 0, arm["box"][4], arm["box"][4], "cm", "y:left", 1)
            board = (by_role("backrest") or by_role("headboard"))
            if board:
                b = board[0]["box"]
                vertical(f"{board[0]['id']}:height", board[0], "back_height" if family != "bed" else "headboard_height", "height", b[1], b[4], b[4] - b[1], "cm", "y:right", 0)
            if key == "front" and by_role("tabletop"):
                t = by_role("tabletop")[0]
                vertical(f"{t['id']}:thickness", t, "top_thickness", "thickness", t["box"][1], t["box"][4], (t["box"][4] - t["box"][1]) * 10, "mm", "y:right", 0)
            if key == "front":
                leg = min(by_role("leg"), key=lambda p: p["box"][0] - p["box"][2])
                cx = (leg["box"][0] + leg["box"][3]) / 2
                vertical(f"{leg['id']}:leg", leg, "leg_height", "length", 0, leg["box"][4], leg["box"][4], "cm", "y:left", 2, [cx])
        url = f"https://files/{family}/{key}.png"
        images[url] = png
        en, ar = TITLES[key]
        views.append({"key": key, "width": size[0], "height": size[1], "camera": "perspective" if key == "main" else "ortho", "title": {"en": en, "ar": ar}, "dims": dims, "url": url})
    materials = [{"part_id": p["id"], "material": {"kind": "fabric", "name": "Beige velvet"} if p["color"] == FABRIC else {"kind": "wood", "name": "Beech", "wood_type": "beech"},
                  "color": p["color"]} for p in parts]
    task, _ = load("chair")
    task = copy.deepcopy(task)
    task["title"] = lang_title or title
    task["description"] = "Solid joints, no visible screws. Deliver assembled."
    task["spec"] = {"quantity": 1, "design": {"title": title, "dimensions": {"width": W / 100, "height": H / 100, "depth": D / 100}, "materials": materials,
                    "views": {"version": 25, "overall": {"width": W, "height": H, "depth": D}, "scale_known": True,
                              "work_order": {"complexity": "medium", "family": family, "views": views, "schedule": rows, "specs": [], "components": []}}}}
    return task, {"views": views, "images": images, "appearance": images[views[0]["url"]], "appearance_ai": False, "textures": {}, "model_materials": {}}
