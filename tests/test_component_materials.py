"""Each component drawing carries its own materials beside it (swatch, board, thickness, surface, paint, colour), from
the customer's exact choices, the model's estimate (said so) or nothing (said so), without shrinking the drawing."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw
from shapely.geometry import box as rect

from app.services import work_order as wo

CAPTURE = json.loads((Path(__file__).parent / "fixtures" / "work_order" / "grey_wardrobe_context.json").read_text())
STORE = "https://example.supabase.co/storage/v1/object/public/cads/u1"
RATTAN = f"{STORE}/textures/rattan.png"
BANNED = ("يُراجع قبل التنفيذ", "Verify before fabrication", "confirm with the customer", "يُؤكد مع العميل", "كما في التصميم", "As designed")

VENEER = {"kind": "wood", "id": "mdf", "name": "MDF", "wood_type": "mdf", "thickness_mm": 18, "unit": "sheet",
          "finish": {"id": "wv", "name": "Walnut veneer", "wood_type": "veneer", "unit": "m2"}}
PAINTED = {"kind": "wood", "id": "mdf", "name": "MDF", "wood_type": "mdf", "thickness_mm": 18, "unit": "sheet",
           "paint": {"id": "p1", "name": "Satin acrylic", "unit": "l", "color": "#2F3E46", "color_name": "Charcoal blue"}}
ENAMEL = {"kind": "paint", "id": "p2", "name": "Gloss enamel", "unit": "l", "color": "#B23A48", "color_name": "Brick red"}
CHOICES = {
    "side_left": {"material": VENEER, "mapUrl": "/woods/walnut.jpg"},
    "side_right": {"material": VENEER, "mapUrl": "/woods/walnut.jpg"},
    "top_panel": {"material": VENEER, "mapUrl": "/woods/walnut.jpg"},
    "base_panel": {"material": {"kind": "wood", "id": "ply", "name": "Plywood", "wood_type": "plywood", "thickness_mm": 18, "unit": "sheet"}},
    "door_upper_left": {"material": PAINTED, "color": "#2F3E46"},
    "drawer_upper": {"material": ENAMEL, "color": "#B23A48"},
    "drawer_lower": {"material": ENAMEL, "color": "#B23A48"},
    "back_panel": {"material": {"kind": "wood", "id": "oak", "name": "Oak", "wood_type": "oak", "thickness_mm": 8, "unit": "m3"}, "mapUrl": RATTAN},
}


def _png(size: tuple[int, int], ink: tuple[float, float, float, float], shade: int = 0) -> bytes:
    """A capture: white, the ghosted model in `ink` (fractions of the picture) and the piece in orange."""
    w, h = size
    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = ink[0] * w, ink[1] * h, ink[2] * w, ink[3] * h
    d.rectangle((x0, y0, x1, y1), fill=(226, 224, 222), outline=(58, 52, 46), width=2)
    d.rectangle((x0 + (x1 - x0) * 0.3, y0 + 6, x0 + (x1 - x0) * 0.45, y1 - 6), fill=(227, 106 + shade, 18))
    out = io.BytesIO()
    im.save(out, "PNG")
    return out.getvalue()


def _task(materials: dict | None = None, ink: tuple[float, float, float, float] = (0.36, 0.08, 0.64, 0.92)) -> tuple[dict, dict[str, bytes]]:
    images: dict[str, bytes] = {}
    views = []
    for v in CAPTURE["views"]:
        url = f"{STORE}/views/{v['key']}.png"
        images[url] = _png((v["width"] // 4, v["height"] // 4), (0.2, 0.1, 0.8, 0.9))
        views.append({**v, "url": url})
    components = []
    for i, c in enumerate(CAPTURE["components"]):
        url = f"{STORE}/views/{c['ref']}.png"
        images[url] = _png((c["width"], c["height"]), ink, i)
        components.append({**c, "url": url})
    names = {p: p.replace("_", " ") for r in CAPTURE["schedule"] for p in r["ids"]}
    design = {"title": "Wardrobe", "dimensions": {"width": 1.8, "height": 2.4, "depth": 0.6},
              "materials": [{"part": names.get(pid, pid), "part_id": pid, **edit} for pid, edit in (materials or {}).items()],
              "views": {"version": CAPTURE["version"], "overall": CAPTURE["overall"],
                        "work_order": {"complexity": CAPTURE["complexity"], "views": views, "schedule": CAPTURE["schedule"], "specs": CAPTURE["specs"], "components": components}}}
    return {"id": "7cc14255-0000-0000-0000-000000000000", "title": "Wardrobe", "spec": {"design": design, "quantity": 1}}, images


def _build(task: dict, images: dict[str, bytes], lang: str = "en", textures: dict[str, bytes] | None = None, model: dict | None = None):
    views = task["spec"]["design"]["views"]["work_order"]["views"]
    return wo.build(task, lang, views=views, images=images, textures=textures or {}, model_materials=model or {})


def _facts(report: dict, ref: str) -> dict[str, str]:
    m = next(x for x in report["materials"] if x["ref"] == ref)
    return dict(m["facts"])


def test_every_card_has_its_materials_beside_a_drawing_of_unchanged_size():
    task, images = _task(CHOICES)
    texture = io.BytesIO()
    Image.new("RGB", (16, 16), "#C9B48A").save(texture, "PNG")
    _, report = _build(task, images, textures={RATTAN: texture.getvalue()})
    cards = {c["ref"]: c for c in report["cards"]}
    assert list(cards) == [c["ref"] for c in CAPTURE["components"]]
    for c in cards.values():
        x, y, w, h = c["box"]
        px, py, pw, ph = c["panel"]
        assert x < px and px + pw < x + w and y < py and py + ph < y + h, f"{c['ref']}: the panel is on its card"
        panel = rect(px, py, px + pw, py + ph)
        assert not any(p.label.intersects(panel) for p in c["placed"]), f"{c['ref']}: no dimension over the materials"
        assert not any(co.tag and co.circle.intersects(panel) for co in c["callouts"])
        assert c["placed"], f"{c['ref']}: its own sizes still drawn"

    of = report["mat_of"]
    assert len(cards["P2"]["materials"]) == 2, "top and base made of different boards: both listed"
    door, drawer, sides, back = (_facts(report, of[r]) for r in ("P6", "P12", "P1", "P4"))
    assert door["Paint"] == "Satin acrylic" and door["Colour"] == "Charcoal blue #2F3E46" and door["Board"] == "MDF"
    assert drawer["Board"] == "Not specified" and drawer["Colour"] == "Brick red #B23A48", "a paint alone never invents its board"
    assert sides["Board"] == "MDF" and sides["Surface"].startswith("Walnut veneer"), "the board and its surface, each on its own line"
    assert back.get("Colour") is None, "a textured wood is its texture: its base colour is not named"
    assert "#2F3E46" in report["texts"], "the colour code drawn on its own (never reordered inside Arabic)"
    assert "8 mm · drawn 6 mm" in report["texts"], "a chosen thickness unlike the drawing says both"

    # the same drawings without the panel: the pictures are exactly as large
    bare_task, bare_images = _task(CHOICES)
    real = wo._panel_blocks
    try:
        wo._panel_blocks = lambda *a, **k: ([], 0.0, 0)
        _, bare = _build(bare_task, bare_images)
    finally:
        wo._panel_blocks = real
    for c in bare["cards"]:
        assert cards[c["ref"]]["image"][2:] == c["image"][2:], f"{c['ref']}: the drawing keeps its size"


def test_swatches_use_the_customers_texture_the_built_in_maps_or_the_paint():
    textures = {RATTAN: b"rattan"}
    assert wo.swatch_image({"texture": RATTAN}, textures) == b"rattan"
    assert wo.swatch_image({"texture": "/woods/walnut.jpg"}, {}) == (wo.WOOD_MAPS / "walnut.jpg").read_bytes()
    assert wo.swatch_image({"texture": f"{STORE}/textures/lost.png", "wood": "oak"}, {}) is None, "an unread upload is never swapped for a stock map"
    assert wo.swatch_image({"texture": None, "wood": "plywood"}, {}) == (wo.WOOD_MAPS / "plywood.jpg").read_bytes()
    assert wo.swatch_image({"texture": None, "wood": "../secret"}, {}) is None
    mats, _ = wo.materials_of({"materials": [{"part_id": p, **e} for p, e in CHOICES.items()]}, CAPTURE["schedule"], {}, "en", {})
    by_part = {r["ids"][0]: r["ref"] for r in CAPTURE["schedule"]}
    of = {ref: m for m in mats for ref in m["refs"]}
    assert of[by_part["door_upper_left"]]["color"] == "#2F3E46" and of[by_part["door_upper_left"]]["texture"] is None, "a painted board shows its paint"
    plywood = next(m for m in mats if m.get("material", {}).get("wood_type") == "plywood")
    assert of[by_part["side_left"]]["wood"] == "veneer" and plywood["wood"] == "plywood" and plywood["refs"] == ["P2"]


def test_estimated_and_unknown_materials_are_said_so_in_both_languages():
    model = {"side_left": {"class": "painted_wood", "finish": "matte", "color": "#555C5E"}, "side_right": {"group": "side_left", "class": "painted_wood"}}
    for lang in ("en", "ar"):
        task, images = _task()
        _, report = _build(task, images, lang, model=model)
        T = wo.L[lang]
        side = _facts(report, report["mat_of"]["P1"])
        assert side[T["m_board"]] == T["m_unset"] and side[T["m_sheen"]] == wo.FINISH["matte"][0 if lang == "ar" else 1]
        assert T["est_photo"] in report["texts"]
        unknown = next(m for m in report["materials"] if m["source"] == "unknown")
        assert unknown["name"] == T["unknown_type"] and T["m_board"] not in dict(unknown["facts"]), "nothing invented"
        assert not [t for t in report["texts"] if any(b in t for b in BANNED)]


def test_a_wide_drawing_keeps_its_size_and_the_materials_take_a_free_corner():
    area = (100.0, 100.0, 400.0, 220.0)
    picture = _png((1200, 640), (0.06, 0.4, 0.94, 0.95))
    ib = wo._image_box(area, (1200, 640), 0)
    panel, region, moved, inside = wo._place_panel(area, ib, (1200, 640), picture, 60.0, rtl=False)
    assert moved == ib and region == area and inside, "no room beside it: the drawing stays put, the dimensions avoid the panel"
    ink = rect(ib[0] + 0.06 * ib[2], ib[1] + 0.05 * ib[3], ib[0] + 0.94 * ib[2], ib[1] + 0.6 * ib[3])
    assert not rect(panel[0], panel[1], panel[0] + panel[2], panel[1] + panel[3]).intersects(ink), "in the blank top corner, clear of the model"

    task, images = _task(CHOICES, ink=(0.04, 0.45, 0.96, 0.96))
    _, report = _build(copy.deepcopy(task), images, "ar")
    for c in report["cards"]:
        px, py, pw, ph = c["panel"]
        assert not any(p.label.intersects(rect(px, py, px + pw, py + ph)) for p in c["placed"])


def test_a_paint_over_a_board_is_accepted_and_its_sheen_separates_it():
    """What the editor saves (the paint is a layer over the board, its sheen the roughness) passes the save's checks, and
    one colour in two sheens is two materials for the carpenter."""
    from app.schemas.design import MaterialEdit

    edit = {"color": "#2F3E46", "metalness": 0, "material": {**PAINTED, "paint": {**PAINTED["paint"], "color_name": "Anthracite grey · RAL 7016", "coats": 2, "quantity": 0.4, "total": None}}}
    saved = MaterialEdit(**{**edit, "roughness": 0.85}).model_dump(exclude_none=True)
    assert saved["material"]["paint"]["color_name"] == "Anthracite grey · RAL 7016"
    assert [wo._sheen({"roughness": r}) for r in (0.85, 0.45, 0.15, None)] == ["matte", "satin", "gloss", None]
    two = [{"part_id": p, **edit, "roughness": r} for p, r in (("door_upper_left", 0.85), ("drawer_upper", 0.15))]
    mats, _ = wo.materials_of({"materials": two}, CAPTURE["schedule"], {}, "en", {})
    chosen = [g for g in mats if g["source"] == "chosen"]
    assert sorted(v for g in chosen for k, v in g["facts"] if k == wo.L["en"]["m_sheen"]) == ["gloss", "matte"]
