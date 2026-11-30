"""Complex furniture rebuilt as a hierarchical spatial assembly (services/layout.py, assembly.py, geometry.py,
decor.py): the photographed LED wardrobe (regression, from its v5 and v6 readings) and synthetic layouts that share
nothing with it (generalization)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.services import decor, geometry, hybrid, layout, mesh_analysis, model_validation, solids
from app.services.glb_size import read_glb

FIX = Path(__file__).parent / "fixtures"
PHOTO = (FIX / "led_wardrobe.png").read_bytes()
SIZE = (2.6, 2.5, 0.65)


def by_id(doc):
    return {c["id"]: c for c in doc["components"]}


def box(c):
    return np.array(c["box"][0]), np.array(c["box"][1])


def anims(doc):
    return {a["component"]: a for a in doc["animation"]["animations"]}


def nodes(glb):
    d, _ = read_glb(glb)
    return d, {n["extras"]["partId"]: n for n in d["nodes"] if (n.get("extras") or {}).get("partId")}


@pytest.fixture(scope="module")
def v6():
    spec = json.loads((FIX / "led_wardrobe.v6.json").read_text())
    glb, doc = hybrid.build_corrected(PHOTO, spec, "wardrobe", "wardrobe", "hybrid", SIZE)
    doc.pop("_pendingImages", None)
    return glb, doc


@pytest.fixture(scope="module")
def v5():
    analysis = json.loads((FIX / "led_wardrobe.v5.json").read_text())["analysis"]
    spec = {"analysis": analysis, "details": hybrid.details_from(analysis, SIZE)}
    glb, doc = hybrid.build_corrected(PHOTO, spec, "wardrobe", "wardrobe", "hybrid", SIZE)
    doc.pop("_pendingImages", None)
    return glb, doc


# ---- regression: the photographed LED wardrobe ----

def test_every_component_the_reading_lists_is_accounted_for_and_in_the_glb(v6, v5):
    for glb, doc in (v6, v5):
        cov = doc["coverage"]
        assert cov["counts"]["unsupported"] == 0 and not cov["truncated"]
        _, n = nodes(glb)
        assert set(n) == {c["id"] for c in doc["components"]}  # one node per part, nothing missing or extra
        for row in cov["components"]:
            if row["status"] in ("reconstructed", "approximate", "inferred"):
                assert row["parts"] and set(row["parts"]) <= set(n), row
        assert not doc["validation"]["errors"], doc["validation"]["errors"]


def test_partial_dividers_end_on_the_boards_the_photo_shows(v6):
    _, doc = v6
    boards = {b["id"]: b for b in doc["layout"]["boards"]}
    left = boards["divider_left"]
    assert {left["ends"]["a"]["to"], left["ends"]["b"]["to"]} == {"wall_base", "shelf_upper_left"}  # base to the wide upper shelf
    lo, hi = box(by_id(doc)["divider_left"])
    assert hi[1] < SIZE[1] - 0.25  # partial: it stops under the upper shelf
    right = boards["divider_right"]
    assert {right["ends"]["a"]["to"], right["ends"]["b"]["to"]} == {"wall_base", "wall_top"}
    assert all(e["agrees"] for e in doc["visualCheck"]["structure"]["ends"] if e["component"].startswith("divider"))


def test_the_wide_upper_shelf_and_narrow_left_shelving(v6):
    _, doc = v6
    p = by_id(doc)
    ulo, uhi = box(p["shelf_upper_left"])
    dlo, dhi = box(p["divider_right"])
    assert abs(uhi[0] - dlo[0]) < 1e-3 and uhi[0] - ulo[0] > 0.35 * SIZE[0]  # wall to the right divider
    llo, lhi = box(p["divider_left"])
    left = [box(p[f"shelf_left_{i}"]) for i in range(1, 7)]
    for lo, hi in left:  # compartment-local: each spans only the narrow column, wall to the left divider
        assert hi[0] <= llo[0] + 1e-3 and lo[0] < -SIZE[0] / 2 + 0.05
    assert len({round(float(lo[1]), 2) for lo, _ in left}) == 6


def test_central_hanging_three_drawers_and_narrow_hanging(v6):
    glb, doc = v6
    p, a = by_id(doc), anims(doc)
    dl, dr = box(p["divider_left"]), box(p["divider_right"])
    rail = p["rail_center"]
    rlo, rhi = box(rail)
    assert rail["geometry"] == "rail" and abs(rlo[0] - dl[1][0]) < 0.03 and abs(rhi[0] - dr[0][0]) < 0.03  # between its compartment's sides
    for i in (1, 2, 3):
        d = p[f"drawer_{i}"]
        lo, hi = box(d)
        assert dl[1][0] - 0.01 <= lo[0] and hi[0] <= dr[0][0] + 0.01  # inside the central compartment
        assert p[f"drawer_{i}_box"]["geometry"] == "drawer_box" and f"drawer_{i}_box" in a[d["id"]]["follow"]
        assert 0 < a[d["id"]]["distance"] <= 0.85 * (box(p[f"drawer_{i}_box"])[1][2] - box(p[f"drawer_{i}_box"])[0][2]) + 1e-3
    narrow = [p["rail_right_upper"], p["rail_right_lower"]]
    assert all(r["geometry"] == "rail" and box(r)[0][0] >= dr[1][0] - 0.03 for r in narrow)
    d, n = nodes(glb)
    tris = lambda pid: d["accessors"][d["meshes"][n[pid]["mesh"]]["primitives"][0]["indices"]]["count"] // 3  # noqa: E731
    assert tris("rail_center") > 12 and tris("drawer_1_box") > 12  # a rod on cups, a box with walls: not single blocks


def test_two_lower_left_drawers_from_the_reading_that_lists_them(v5):
    _, doc = v5
    p, a = by_id(doc), anims(doc)
    llo, lhi = box(p["divider_left"])
    for i in (1, 2):
        lo, hi = box(p[f"drawer_left_{i}"])
        assert hi[0] <= llo[0] + 0.01 and f"drawer_left_{i}_box" in a[f"drawer_left_{i}"]["follow"]
    assert lhi[1] < SIZE[1] - 0.25  # the divider the reading drew through the drawers was moved, not kept
    assert any(r["component"] == "divider_left" and r["status"] == "approximate" for r in doc["coverage"]["components"])


def test_the_sliding_door_its_diagonal_grooves_finishes_and_travel(v6):
    glb, doc = v6
    p, a = by_id(doc), anims(doc)
    door = p["door_right"]
    lo, hi = box(door)
    assert hi[0] - lo[0] > 1.0 and door["geometry"] == "paths"
    paths = next(d for d in doc["hybrid"]["decorations"] if d["component"] == "door_right" and d["decoration"] == "paths")["paths"]
    grooves = [g for g in paths if g["type"] == "groove"]
    assert len(grooves) == 4 and all(g["depthM"] <= solids.PATH_MAX_CUT * (hi[2] - lo[2]) + 1e-9 for g in grooves)  # never through the door
    slants = [abs(np.degrees(np.arctan2(g["points"][1][1] - g["points"][0][1], g["points"][1][0] - g["points"][0][0]))) % 180 for g in grooves]
    assert all(10 < s < 170 and abs(s - 90) > 10 for s in slants)  # diagonal, not horizontal or vertical
    region = next(c for c in doc["components"] if c["kind"] == "inlay" and c["host"] == "door_right")
    assert region["id"] in a["door_right"]["follow"] and region["class"] == "decorative"
    c1 = np.array([int(door["material"]["color"][i:i + 2], 16) for i in (1, 3, 5)])
    c2 = np.array([int(region["material"]["color"][i:i + 2], 16) for i in (1, 3, 5)])
    assert np.abs(c1 - c2).max() > 25  # two finishes
    travel = abs(a["door_right"]["distance"])
    assert 0.05 < travel <= hi[0] - lo[0] and a["door_right"]["track"] == 0
    assert doc["layout"]["tracks"]["count"] == 1  # one door photographed: no second door or track invented


def test_led_strips_are_emissive_optional_and_unwired(v6):
    glb, doc = v6
    leds = [c for c in doc["components"] if c["kind"] == "led_strip"]
    assert len(leds) == 8 and all(c["light"]["optional"] and c["light"]["wiring"] is False for c in leds)
    d, n = nodes(glb)
    for c in leds:
        mat = d["materials"][d["meshes"][n[c["id"]]["mesh"]]["primitives"][0]["material"]]
        assert max(mat["emissiveFactor"]) > 0.3
    assert {s["component"] for s in doc["lighting"]["strips"]} == {c["id"] for c in leds} and doc["lighting"]["optional"]


def test_no_paid_call_and_no_publishing_blocker(v6):
    _, doc = v6
    v = doc["validation"]
    assert v["usable"] and v["publishable"]
    assert all(r.get("source") == "visual check" for r in doc["visualCorrection"]["rounds"])  # deterministic rounds only


# ---- generalization: layouts that share nothing with the wardrobe ----

OBJ = [0.05, 0.05, 0.95, 0.95]
BG, WOOD, WHITE, DARK = (200, 200, 205), (170, 130, 90), (235, 232, 225), (60, 55, 50)


def comp(id_, kind, box_, **kw):
    c = {"id": id_, "name": kw.pop("name", id_.replace("_", " ")), "kind": kind, "box": box_, "materialClass": kw.pop("cls", "painted_wood"),
         "color": kw.pop("color", "#AA825A"), "role": "structural", "visibility": "visible", "confidence": 0.9, "relations": [],
         "decoration": "none", "complexity": "regular", "finish": "satin", "material": "", "texture": "", "motion": {"type": "none"}}
    c.update(kw)
    return c


def drawn(comps, w=900, h=900) -> bytes:
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    X = lambda f: int((OBJ[0] + f * (OBJ[2] - OBJ[0])) * w)  # noqa: E731
    Y = lambda f: int((OBJ[1] + f * (OBJ[3] - OBJ[1])) * h)  # noqa: E731
    order = sorted(comps, key=lambda c: -(c["box"][2] - c["box"][0]) * (c["box"][3] - c["box"][1]))
    for c in order:
        x0, y0, x1, y1 = c["box"]
        rgb = tuple(int(c["color"][i:i + 2], 16) for i in (1, 3, 5)) if c.get("color") else WOOD
        d.rectangle((X(x0), Y(y0), X(x1), Y(y1)), fill=rgb, outline=DARK)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def build(comps, size, family="cabinet", photo=None):
    body = comp("body", "carcass", [0, 0, 1, 1], logical=False)
    spec = {"details": {"bbox": OBJ, "width_m": size[0], "height_m": size[1], "depth_m": size[2], "dimension_source": "vendor", "object_type": family},
            "analysis": {"objectType": family, "components": [body, *comps], "movable": True, "bodyId": "body"}}
    glb, doc = hybrid.build(photo or drawn([body, *comps]), spec, family, family, "hybrid", size)
    assert glb is not None, doc
    doc.pop("_pendingImages", None)
    glb, doc = model_validation.validate_and_repair(glb, doc)
    return glb, doc


def drawer(id_, box_, **kw):
    return comp(id_, "drawer_front", box_, role="functional", motion={"type": "slide", "direction": "front", "confidence": 0.8}, **kw)


def door(id_, box_, hinge, **kw):
    return comp(id_, "door", box_, role="functional", motion={"type": "rotate", "hinge": hinge, "confidence": 0.8}, **kw)


def sliding(id_, box_, track=None, **kw):
    return comp(id_, "sliding_door", box_, role="functional", motion={"type": "slide", "direction": None, "confidence": 0.8}, track=track, **kw)


def assert_clean(doc):
    assert not doc["validation"]["errors"], doc["validation"]["errors"]
    assert doc["coverage"]["counts"]["unsupported"] == 0, [r for r in doc["coverage"]["components"] if r["status"] == "unsupported"]


def test_nested_compartments_keep_their_shelves_local():
    # a tall unit: a divider at 0.5, the left half split by a shelf at 0.5, its lower half split again by a short
    # divider with a shelf in each cubby
    comps = [comp("divider_main", "divider", [0.49, 0.02, 0.51, 0.98]), comp("shelf_left_mid", "shelf", [0.02, 0.49, 0.49, 0.51]),
             comp("divider_short", "divider", [0.245, 0.51, 0.265, 0.98]),
             comp("shelf_cubby_a", "shelf", [0.02, 0.74, 0.245, 0.76]), comp("shelf_cubby_b", "shelf", [0.265, 0.70, 0.49, 0.72]),
             comp("shelf_right", "shelf", [0.51, 0.33, 0.98, 0.35])]
    glb, doc = build(comps, (1.2, 2.0, 0.5))
    assert_clean(doc)
    p = by_id(doc)
    boards = {b["id"]: b for b in doc["layout"]["boards"]}
    assert {boards["divider_short"]["ends"]["a"]["to"], boards["divider_short"]["ends"]["b"]["to"]} == {"wall_base", "shelf_left_mid"}
    s = box(p["divider_short"])
    a, b = box(p["shelf_cubby_a"]), box(p["shelf_cubby_b"])
    assert a[1][0] <= s[0][0] + 1e-3 and b[0][0] >= s[1][0] - 1e-3  # each shelf in its own cubby
    depth = max(n["id"].count(".") for n in doc["layout"]["compartments"])
    assert depth >= 3


def test_asymmetric_shelves_stop_at_their_divider():
    comps = [comp("divider", "divider", [0.29, 0.02, 0.31, 0.98]),
             *[comp(f"shelf_l{i}", "shelf", [0.02, y, 0.29, y + 0.02]) for i, y in enumerate((0.2, 0.45, 0.7))],
             *[comp(f"shelf_r{i}", "shelf", [0.31, y, 0.98, y + 0.02]) for i, y in enumerate((0.3, 0.6))]]
    glb, doc = build(comps, (1.5, 1.8, 0.4), "bookcase")
    assert_clean(doc)
    p = by_id(doc)
    d = box(p["divider"])
    for i in range(3):
        assert box(p[f"shelf_l{i}"])[1][0] <= d[0][0] + 1e-3
    for i in range(2):
        assert box(p[f"shelf_r{i}"])[0][0] >= d[1][0] - 1e-3
    heights = sorted(round(float(box(p[k])[0][1]), 2) for k in p if k.startswith("shelf_"))
    assert len(set(heights)) == 5  # no uniform grid: each shelf at its own height


def test_kitchen_base_unit_with_doors_and_a_drawer_stack():
    comps = [door("door_l", [0.02, 0.05, 0.33, 0.96], "left"), door("door_r", [0.34, 0.05, 0.65, 0.96], "right"),
             comp("divider", "divider", [0.655, 0.02, 0.67, 0.98]),
             *[drawer(f"drawer_{i}", [0.68, 0.05 + i * 0.31, 0.98, 0.05 + (i + 1) * 0.31 - 0.01]) for i in range(3)],
             *[comp(f"handle_{i}", "handle", [0.78, 0.15 + i * 0.31, 0.88, 0.17 + i * 0.31], cls="metal", color="#C0C0C0", role="functional",
                    relations=[{"type": "attached_to", "target": f"drawer_{i}"}]) for i in range(3)]]
    glb, doc = build(comps, (1.2, 0.86, 0.6), "kitchen")
    assert_clean(doc)
    a = anims(doc)
    assert a["door_l"]["type"] == "rotation" and a["door_r"]["type"] == "rotation"
    for i in range(3):
        assert {f"drawer_{i}_box", f"handle_{i}"} <= set(a[f"drawer_{i}"]["follow"])


def test_open_bookshelf_has_no_invented_fronts_or_boxes():
    cols = (0.02, 0.26, 0.5, 0.74, 0.98)
    comps = [comp(f"divider_{i}", "divider", [x - 0.01, 0.02, x + 0.01, 0.98]) for i, x in enumerate(cols[1:-1])]
    comps += [comp(f"shelf_{c}_{r}", "shelf", [cols[c] + 0.01, y, cols[c + 1] - 0.01, y + 0.015]) for c in range(4) for r, y in enumerate((0.25, 0.5, 0.75))]
    glb, doc = build(comps, (1.6, 1.9, 0.35), "bookcase")
    assert_clean(doc)
    kinds = {c["kind"] for c in doc["components"]}
    assert not kinds & {"drawer_box", "door", "sliding_door", "track", "led_strip"}
    p = by_id(doc)
    for c in range(4):  # every shelf spans exactly its own column
        lo, hi = box(p[f"shelf_{c}_0"])
        assert hi[0] - lo[0] < 1.6 / 4 + 0.01


def test_tv_unit_with_round_legs_and_side_drawers():
    comps = [comp("divider_l", "divider", [0.32, 0.02, 0.34, 0.8]), comp("divider_r", "divider", [0.66, 0.02, 0.68, 0.8]),
             drawer("drawer_l", [0.02, 0.05, 0.32, 0.78]), drawer("drawer_r", [0.68, 0.05, 0.98, 0.78]),
             comp("leg_l", "leg", [0.05, 0.82, 0.08, 1.0], name="Left round leg", shape="round tapered leg"),
             comp("leg_r", "leg", [0.92, 0.82, 0.95, 1.0], name="Right round leg", shape="round tapered leg")]
    glb, doc = build(comps, (1.8, 0.55, 0.42), "tv_unit")
    assert_clean(doc)
    p = by_id(doc)
    assert p["leg_l"]["geometry"] == "post" and box(p["side_left"])[0][1] > 0.05  # the carcass stands on its legs
    assert {"drawer_l_box", "drawer_r_box"} <= set(p)


def test_desk_pedestal_drawers():
    comps = [comp("divider", "divider", [0.64, 0.05, 0.66, 0.98]),
             *[drawer(f"drawer_{i}", [0.67, 0.08 + i * 0.3, 0.98, 0.08 + (i + 1) * 0.3 - 0.01]) for i in range(3)]]
    glb, doc = build(comps, (1.4, 0.75, 0.6), "desk")
    assert_clean(doc)
    a = anims(doc)
    assert all(f"drawer_{i}_box" in a[f"drawer_{i}"]["follow"] for i in range(3))


def test_multi_track_sliding_doors_unequal_widths():
    comps = [sliding("door_a", [0.02, 0.03, 0.45, 0.97], track=1), sliding("door_b", [0.42, 0.03, 0.70, 0.97], track=0),
             sliding("door_c", [0.67, 0.03, 0.98, 0.97], track=1)]
    glb, doc = build(comps, (2.4, 2.2, 0.62), "wardrobe")
    assert_clean(doc)
    p, a = by_id(doc), anims(doc)
    widths = [box(p[k])[1][0] - box(p[k])[0][0] for k in ("door_a", "door_b", "door_c")]
    assert max(widths) - min(widths) > 0.2  # as photographed, not made equal
    assert box(p["door_b"])[1][2] > box(p["door_a"])[1][2]  # track 0 is the front
    for k in ("door_a", "door_c"):  # on the rear track the two doors meet: each slides only as far as the other allows
        assert abs(a[k]["distance"]) <= widths[0] + 1e-3
    assert doc["layout"]["tracks"]["count"] == 2 and {a[k]["track"] for k in ("door_a", "door_b", "door_c")} == {0, 1}


def test_mixed_hinged_and_sliding_fronts():
    comps = [door("door_h", [0.02, 0.03, 0.32, 0.97], "left"), comp("divider", "divider", [0.33, 0.02, 0.345, 0.98]),
             sliding("door_s1", [0.35, 0.03, 0.68, 0.97]), sliding("door_s2", [0.66, 0.03, 0.98, 0.97])]
    glb, doc = build(comps, (2.2, 2.1, 0.6), "wardrobe")
    assert_clean(doc)
    a = anims(doc)
    assert a["door_h"]["type"] == "rotation" and a["door_s1"]["type"] == "translation" and a["door_s2"]["type"] == "translation"
    p = by_id(doc)
    assert box(p["door_h"])[1][2] < box(p["door_s1"])[1][2] + 1e-6 or box(p["door_h"])[1][2] < box(p["door_s2"])[1][2] + 1e-6


def test_decorated_panels_polyline_curve_arc_raised_and_inlay():
    decos = [{"type": "groove", "shape": "polyline", "points": [[0.1, 0.1], [0.5, 0.3], [0.9, 0.1]], "widthMm": 6},
             {"type": "channel", "shape": "curve", "points": [[0.1, 0.5], [0.3, 0.4], [0.7, 0.6], [0.9, 0.5]], "widthMm": 5, "profile": "v"},
             {"type": "groove", "shape": "arc", "points": [[0.2, 0.9], [0.5, 0.7], [0.8, 0.9]], "widthMm": 4, "profile": "u"},
             {"type": "raised", "shape": "line", "points": [[0.05, 0.95], [0.95, 0.95]], "widthMm": 8},
             {"type": "inlay", "shape": "polygon", "points": [[0.4, 0.42], [0.6, 0.42], [0.6, 0.58], [0.4, 0.58]], "closed": True, "color": "#C9A227", "materialClass": "metal"}]
    comps = [door("door", [0.02, 0.03, 0.98, 0.97], "left", decoration="grooved", decorations=decos)]
    glb, doc = build(comps, (0.6, 1.8, 0.4), "wardrobe")
    assert_clean(doc)
    p = by_id(doc)
    assert p["door"]["geometry"] == "paths"
    made = next(d for d in doc["hybrid"]["decorations"] if d["component"] == "door" and d["decoration"] == "paths")["paths"]
    assert [m["type"] for m in made] == ["groove", "channel", "groove", "raised", "inlay"]
    inlay = next(c for c in doc["components"] if c["kind"] == "inlay")
    assert inlay["host"] == "door" and inlay["id"] in anims(doc)["door"]["follow"] and inlay["material"]["color"] == "#C9A227"
    lo, hi = box(p["door"])
    assert hi[2] - lo[2] < 0.03  # raised strip proud by millimetres, the door not thickened into a block


def test_curved_paths_are_sampled_as_curves():
    arc = solids.sample_path([[0, 0.5], [0.5, 0.0], [1, 0.5]], "arc")
    r = np.linalg.norm(arc - np.array([0.5, 0.5]), axis=1)
    assert len(arc) > 20 and np.allclose(r, 0.5, atol=1e-6)  # a true circle through the three points
    curve = solids.sample_path([[0, 0], [0.3, 0.4], [0.7, -0.4], [1, 0]], "curve")
    assert len(curve) > 30 and np.allclose(curve[0], [0, 0]) and np.allclose(curve[-1], [1, 0])


def test_corner_unit_side_return_is_built_or_reported_never_silently_lost():
    comps = [door("door", [0.02, 0.03, 0.6, 0.97], "left"),
             comp("return_panel", "side_panel", [0.62, 0.02, 0.98, 0.98], name="Corner return side")]
    glb, doc = build(comps, (1.6, 2.0, 0.6), "wardrobe")
    rows = {r["component"]: r for r in doc["coverage"]["components"]}
    assert set(rows) == {"body", "door", "return_panel"}
    assert all(r["status"] in hybrid.COVERAGE for r in rows.values())


# ---- the parts underneath ----

def test_layout_relocates_a_divider_drawn_through_drawers():
    W, H = 2.0, 2.0
    walls_interior = (-0.98, 0.02, 0.98, 1.98)
    observed = [{"id": "div", "orient": "v", "rect": [-0.41, 0.02, -0.39, 1.6], "spec": {"id": "div"}},
                {"id": "s1", "orient": "h", "rect": [-0.98, 1.59, 0.98, 1.61], "spec": {"id": "s1"}},
                *[{"id": f"s{i}", "orient": "h", "rect": [-0.98, y - 0.01, -0.7, y + 0.01], "spec": {"id": f"s{i}"}} for i, y in ((2, 1.2), (3, 0.9), (4, 0.6))]]
    occluders = [[-0.45, 0.05, -0.05, 0.5, "drawer", "drawer_front"]]
    solved = layout.solve(observed, walls_interior, {}, occluders, W, H, 0.018)
    div = next(b for b in solved["boards"] if b.id == "div")
    assert abs(div.pos - (-0.7)) < 0.05  # onto the line the short shelves end on, off the drawers


def test_photo_lines_found_and_refined():
    img = Image.new("RGB", (400, 800), (180, 170, 160))
    d = ImageDraw.Draw(img)
    d.line((0, 100, 399, 500), fill=(90, 85, 80), width=6)
    face = np.asarray(img)
    lines = decor.detect(face)
    assert len(lines) == 1 and lines[0]["widthFrac"]
    (u0, v0), (u1, v1) = sorted(lines[0]["points"])
    assert abs(u0) < 0.03 and abs(v0 - 0.125) < 0.03 and abs(u1 - 1) < 0.03 and abs(v1 - 0.625) < 0.03
    refined = decor.refine([{"type": "groove", "shape": "line", "points": [[0.0, 0.15], [1.0, 0.6]]}], lines, 0.5)
    assert refined[0]["photoConfirmed"] == "1/1" and abs(refined[0]["points"][0][1] - 0.125) < 0.03


def test_schema_v6_parses_layout_decorations_and_truncation():
    extra = [{"id": f"shelf_{i}", "name": f"Shelf {i}", "kind": "shelf", "box": [0, 0.01 * i, 1, 0.01 * i + 0.01]} for i in range(mesh_analysis.MAX_COMPONENTS + 1)]
    raw = {"objectType": "wardrobe", "components": [
        {"id": "door", "name": "Door", "kind": "sliding_door", "box": [0, 0, 1, 1], "track": 1,
         "decorations": [{"type": "groove", "shape": "line", "points": [[0, 0], [1, 1]]}, {"type": "groove", "points": [[0.5, 0.5]]}],
         "materialRegions": [{"polygon": [[0, 0], [1, 0], [0, 1]], "color": "c9a227"}], "endsAt": ["nope", "door"]},
        {"id": "led", "name": "LED", "kind": "led_strip", "box": [0, 0, 0.1, 1], "lightColor": "#ffe3b5"}, *extra],
        "layout": {"version": 1, "compartments": [{"id": "c1", "box": [0, 0, 1, 1], "contents": ["door", "ghost"]}]}}
    a = mesh_analysis.parse(json.dumps(raw))
    assert a.truncated == 3 and len(a.components) == mesh_analysis.MAX_COMPONENTS
    door = next(c for c in a.components if c.id == "door")
    assert len(door.decorations) == 1 and door.materialRegions[0].color == "#C9A227" and door.endsAt == [None, None] and door.track == 1
    assert a.layout.compartments[0].contents == ["door"]


def test_registry_picks_handlers_by_semantic_properties():
    part = lambda **kw: {"id": "p", "kind": "shelf", "geometry": "panel", "lo": np.zeros(3), "hi": np.array([1, 0.02, 0.4]), **kw}  # noqa: E731
    pick = lambda p, s=None: geometry.select(p, s, {"bands": {}})  # noqa: E731
    assert pick(part(geometry="rail")) == "rail"
    assert pick(part(geometry="drawer_box")) == "drawer_box"
    assert pick(part(geometry="led")) == "led"
    assert pick(part(kind="track")) == "track"
    assert pick(part(), {"id": "p", "decorations": [{"type": "groove", "points": [[0, 0], [1, 1]]}]}) == "paths"
    assert pick(part(), {"id": "p"}) == "board"
    assert geometry.provider_part({"complexity": "complex"}) and not geometry.provider_part({"complexity": "regular"})


def test_structural_corrections_are_gated_and_applied():
    ids = {"door", "shelf", "divider"}
    assert hybrid.check_correction({"op": "divider_endpoint", "component": "divider", "endsAt": ["shelf", None]}, ids)
    assert hybrid.check_correction({"op": "divider_endpoint", "component": "divider", "endsAt": ["ghost"]}, ids) is None
    assert hybrid.check_correction({"op": "add_component", "component": "rail_2", "kind": "hanging_rail", "rect": [0.1, 0.1, 0.5, 0.12]}, ids)
    assert hybrid.check_correction({"op": "add_component", "component": "sofa", "kind": "sofa", "rect": [0.1, 0.1, 0.5, 0.12]}, ids) is None
    assert hybrid.check_correction({"op": "sliding_coverage", "component": "door", "rect": [0.5, 0, 1, 1], "track": 7}, ids) is None
    assert hybrid.check_correction({"op": "explode", "component": "door"}, ids) is None
    analysis = {"components": [{"id": "door", "kind": "sliding_door"}, {"id": "shelf", "kind": "shelf"}, {"id": "divider", "kind": "divider"}]}
    out, applied = hybrid.apply_corrections(analysis, [
        {"op": "divider_endpoint", "component": "divider__2", "endsAt": ["shelf", "ghost"]},
        {"op": "sliding_coverage", "component": "door", "rect": [0.4, 0, 1, 1], "track": 1},
        {"op": "decoration_path", "component": "door", "decorations": [{"type": "groove", "points": [[0, 0], [1, 1]]}, {"type": "groove", "points": [[0, 0]]}]},
        {"op": "add_component", "component": "rail_2", "kind": "hanging_rail", "rect": [0.1, 0.1, 0.5, 0.12]}])
    c = {x["id"]: x for x in out["components"]}
    assert c["divider"]["endsAt"] == ["shelf", None] and c["door"]["track"] == 1 and c["door"]["frontRect"] == [0.4, 0, 1, 1]
    assert len(c["door"]["decorations"]) == 1 and c["rail_2"]["kind"] == "hanging_rail" and len(applied) == 4
    assert "endsAt" not in analysis["components"][2]  # the reading itself is untouched


def test_grooves_never_cut_through_and_stay_closed():
    lo, hi = np.array([0, 0, 0]), np.array([0.6, 1.8, 0.018])
    s, made, _ = solids.decorate_paths(solids.box(lo, hi), lo, hi, [{"type": "groove", "shape": "line", "points": [[0, 0.2], [1, 0.8]], "depthMm": 50}])
    assert made[0]["depthM"] <= solids.PATH_MAX_CUT * 0.018 + 1e-9
    pos, _, _, idx = solids.mesh_arrays(s)
    assert model_validation._closed(pos.astype(np.float32).astype(float), idx)
    assert abs(s.volume() - 0.6 * 1.8 * 0.018) > 0  # something was cut
